#!/usr/bin/env python3
"""Fast-FoundationStereo (FFS) depth prototype for recorded wand episodes.

For each episode, reads the D405 left/right IR pair from the unified zarr, runs FFS and
compares it with the D405's own depth. It then puts both point clouds into the fixture
frame (tag pose x D405 mount), measures signed distance to the bare stringer mesh (Fix B
field), and builds a scanner-style top-down heatmap.

Runs in the separate ``ffs`` conda env (torch 2.6 + FFS deps, see README.md here), not
``pyrite``. FFS code and weights live outside the repo (``--ffs-repo``).

    ~/miniforge3/envs/ffs/bin/python UMIFT_Data/ffs_depth/ffs_episode.py \\
        --dataset-dir /mnt/data/umidata/ft/datasets/stringer_v3.5_dagger --episodes 3 9

Output: ``<out-root>/<dataset>/ep<NNN>_<stem>/``, read by the review server (``--ffs-root``):
  ffs.zarr          depth_ffs / depth_native (T,240,320) m, dist_ffs / dist_native (T,240,320) mm,
                    heat_live (T,GH,GW) mm, per-frame stats
  *.mp4             depth_ffs, depth_native, dist_ffs, heat_live (rgb_0 frame aligned: start pad repeated)
  heat_*.png/.npy   episode heatmaps (FFS vs native)
  cloud.npz         fused on-mold points (fixture frame) + mean signed distance, for the 3D view
  stats.json        timing, f*B fit, FFS-vs-native agreement, coverage, distance stats
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import zarr

WS = Path("/home/boeing/umi_ft_ws")
DEFAULT_FFS_REPO = Path("/home/boeing/third_party/Fast-FoundationStereo")
DEFAULT_MOLD = "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb/shared/fixb_field.npz"
DEFAULT_OUT = "/mnt/data/umidata/ft/ffs_depth_proto"

# D405 at 640x480: rectified IR1 intrinsics. Measured on the robot-wrist unit (serial
# 335122272736); the wand unit differs by ~0.5% in f (its color fx is 392.2 vs 394.0).
# f*B is fitted per episode against the D405's own depth (same unit, factory calib), and fx
# is then f*B / baseline. cx, cy come from the robot unit (unknown for the wand).
IR_CX, IR_CY = 325.93, 239.42
BASELINE_M = 0.018034  # IR1->IR2, robot unit; nominal D405 is 18 mm
DEPTH_SCALE = 1e-4  # D405 z16 units (0.1 mm)

ZMIN, ZMAX = 0.05, 0.50  # m, valid camera depth range
ON_MOLD_MM = 15.0  # |signed distance| below this counts as "on the mold"
DS = 2  # pixel stride for point clouds / camera-view maps (480x640 -> 240x320)
GRID_M = 0.002  # heatmap cell
VIDEO_FPS = 15  # matches review/video.py
HEAT_CLIM = (-3.0, 3.0)  # mm, heatmap colour range (signed: +ve = above the bare mold)
DIST_CLIM = (-5.0, 5.0)  # mm, camera-view distance colour range
DEPTH_CLIM = (0.08, 0.30)  # m


# ---------------------------------------------------------------------------- frames
def _load_frame_conventions():
    import importlib.util
    p = WS / "Robotiq-portable-real2sim/python/frame_conventions.py"
    spec = importlib.util.spec_from_file_location("frame_conventions", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def T_tcp_cam() -> np.ndarray:
    """D405 optical (colour) frame in TCP, from the SSOT. IR1 ~= colour on the D405 (0.6 deg)."""
    return _load_frame_conventions().default_T_tcp_d405()


# ---------------------------------------------------------------------------- FFS
class FFS:
    def __init__(self, repo: Path, model: str, valid_iters: int, max_disp: int):
        import torch
        sys.path.insert(0, str(repo))
        from core.utils.utils import InputPadder  # noqa: F401
        from Utils import AMP_DTYPE
        self.torch, self.amp = torch, AMP_DTYPE
        torch.autograd.set_grad_enabled(False)
        m = torch.load(repo / "weights" / model / "model_best_bp2_serialize.pth", map_location="cpu", weights_only=False)
        m.args.valid_iters, m.args.max_disp = valid_iters, max_disp
        self.model, self.iters = m.cuda().eval(), valid_iters

    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Batch (B,H,W) uint8 left/right -> (B,H,W) float32 disparity in px."""
        from core.utils.utils import InputPadder
        t = self.torch
        a = t.as_tensor(left).cuda().float()[:, None].expand(-1, 3, -1, -1).contiguous()
        b = t.as_tensor(right).cuda().float()[:, None].expand(-1, 3, -1, -1).contiguous()
        p = InputPadder(a.shape, divis_by=32, force_square=False)
        a, b = p.pad(a, b)
        with t.amp.autocast("cuda", enabled=True, dtype=self.amp):
            d = self.model.forward(a, b, iters=self.iters, test_mode=True, optimize_build_volume="pytorch1")
        return p.unpad(d.float()).cpu().numpy().reshape(left.shape)


# ---------------------------------------------------------------------------- mold
class Mold:
    def __init__(self, field_path: str):
        import open3d as o3d
        d = np.load(field_path, allow_pickle=False)
        v = np.asarray(d["vertices"], np.float32)
        f = np.asarray(d["faces"], np.int32)
        vn = np.asarray(d["normals"], np.float64)
        self.apron_v = np.asarray(d["is_apron"], bool) if "is_apron" in d.files else np.zeros(len(v), bool)
        self.face_apron = self.apron_v[f].any(axis=1)
        fn = vn[f].sum(axis=1)
        self.face_n = (fn / np.linalg.norm(fn, axis=1, keepdims=True)).astype(np.float32)
        mesh = o3d.t.geometry.TriangleMesh()
        mesh.vertex.positions = o3d.core.Tensor(v)
        mesh.triangle.indices = o3d.core.Tensor(f)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(mesh)
        self.o3d = o3d
        keep = ~self.apron_v
        self.lo = v[keep].min(0)
        self.hi = v[keep].max(0)

    def signed_distance(self, pts: np.ndarray):
        """Signed distance (m) along the field normal (+ve = on the normal side) and apron flag."""
        q = self.scene.compute_closest_points(self.o3d.core.Tensor(pts.astype(np.float32)))
        cp = q["points"].numpy()
        pid = q["primitive_ids"].numpy().astype(np.int64)
        n = self.face_n[pid]
        diff = pts - cp
        dist = np.linalg.norm(diff, axis=1)
        sgn = np.sign((diff * n).sum(1))
        return sgn * dist, self.face_apron[pid]


    def refine(self, pts: np.ndarray, gates_mm=(20.0, 10.0, 6.0, 4.0), iters_per_gate=3, damping=1e-2):
        """Small rigid correction D (4x4, fixture frame) that pulls ``pts`` onto the mesh.

        Damped point-to-plane Gauss-Newton about the cloud centroid. The stringer is close to
        an extrusion, so motion along its axis is unobservable; the damping keeps those
        directions at zero instead of letting them slide like plain ICP does.
        """
        D = np.eye(4)
        c = pts.mean(0)
        for gate in gates_mm:
            for _ in range(iters_per_gate):
                p = pts @ D[:3, :3].T + D[:3, 3]
                q = self.scene.compute_closest_points(self.o3d.core.Tensor(p.astype(np.float32)))
                cp = q["points"].numpy().astype(np.float64)
                n = self.face_n[q["primitive_ids"].numpy().astype(np.int64)].astype(np.float64)
                r = ((p - cp) * n).sum(1)
                m = np.abs(r) < gate / 1000
                if m.sum() < 200:
                    return D, int(m.sum())
                pc, nn, rr = p[m] - c, n[m], r[m]
                w = np.minimum(1.0, 0.002 / np.maximum(np.abs(rr), 1e-9))  # Huber, 2 mm
                J = np.hstack([np.cross(pc, nn), nn])
                A = (J * w[:, None]).T @ J
                b = (J * w[:, None]).T @ rr
                lam = damping * np.trace(A) / 6
                x = -np.linalg.solve(A + lam * np.eye(6), b)
                w_, t_ = x[:3], x[3:]
                th = np.linalg.norm(w_)
                K = np.array([[0, -w_[2], w_[1]], [w_[2], 0, -w_[0]], [-w_[1], w_[0], 0]])
                R = np.eye(3) + (np.sin(th) / th if th > 1e-12 else 1.0) * K + \
                    ((1 - np.cos(th)) / th ** 2 if th > 1e-12 else 0.5) * K @ K
                step = np.eye(4)
                step[:3, :3] = R
                step[:3, 3] = c + t_ - R @ c  # rotate about the centroid
                D = step @ D
        return D, int(m.sum())


# ---------------------------------------------------------------------------- helpers
def colorize(x, lo, hi, cmap=cv2.COLORMAP_TURBO, invalid=(40, 40, 40)):
    """float map -> RGB uint8; non-finite = invalid colour."""
    ok = np.isfinite(x)
    n = np.clip((np.nan_to_num(x, nan=lo) - lo) / (hi - lo), 0, 1)
    im = cv2.applyColorMap((n * 255).astype(np.uint8), cmap)[..., ::-1].copy()
    im[~ok] = invalid
    return im


def diverging(x, lo, hi):
    """Signed map -> blue/white/red RGB (matplotlib-free)."""
    ok = np.isfinite(x)
    n = np.clip((np.nan_to_num(x, nan=0.0) - lo) / (hi - lo), 0, 1)  # 0..1, 0.5 = zero
    r = np.where(n > 0.5, 1.0, 2 * n)
    b = np.where(n < 0.5, 1.0, 2 * (1 - n))
    g = 1 - 2 * np.abs(n - 0.5)
    im = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    im[~ok] = (60, 60, 60)
    return im


def heat_rgb(h):
    return colorize(h, *HEAT_CLIM, cmap=cv2.COLORMAP_VIRIDIS, invalid=(255, 255, 255))


class Mp4:
    def __init__(self, path: Path, w: int, h: int):
        self.path = path
        tmp = path.with_suffix(".tmp.mp4")
        self.tmp = tmp
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(VIDEO_FPS), "-i", "-", "-c:v", "libx264", "-g", "1", "-crf", "20", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(tmp)], stdin=subprocess.PIPE)

    def write(self, im):
        self.p.stdin.write(np.ascontiguousarray(im, np.uint8).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")
        os.replace(self.tmp, self.path)


def backproject(Z, fx, fy, cx, cy):
    """(H,W) depth at DS stride (already strided) -> (H,W,3) camera points."""
    h, w = Z.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * DS
    v = v * DS
    return np.stack([(u - cx) * Z / fx, (v - cy) * Z / fy, Z], -1)


def pose_at(traj_t, traj_T, t):
    """Nearest-sample tag pose (tag traj is solved at the camera timestamps)."""
    i = int(np.clip(np.searchsorted(traj_t, t), 0, len(traj_t) - 1))
    if i > 0 and abs(traj_t[i - 1] - t) < abs(traj_t[i] - t):
        i -= 1
    return traj_T[i], abs(traj_t[i] - t)


# ---------------------------------------------------------------------------- episode
def process_episode(ds_dir: Path, idx: int, ffs: FFS, mold: Mold, out_root: Path, args) -> dict:
    unified = sorted(glob.glob(str(ds_dir / "zarr" / "*_unified.zarr")))
    stem = Path(unified[idx]).name.replace("_unified.zarr", "")
    u = zarr.open(unified[idx], "r")
    acp = zarr.open(str(ds_dir / "acp_replay_buffer.zarr"), "r")
    n_rgb = acp["data"][f"episode_{idx}"]["rgb_0"].shape[0]
    cam = u["camera"]
    T = cam["infrared_1/frames"].shape[0]
    pad = n_rgb - T
    assert pad >= 0, f"acp episode {idx} shorter than unified {stem}"
    tr = np.load(ds_dir / "tag_traj" / f"{stem}_ee_master.npz", allow_pickle=True)
    traj_t, traj_T = tr["timestamp_sec_unified"], tr["T_master_tcp"]
    cam_t = np.asarray(cam["infrared_1/timestamp_sec_unified"][:])
    out = out_root / ds_dir.name / f"ep{idx:03d}_{stem}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[ffs] {ds_dir.name} ep{idx} {stem}: {T} frames (+{pad} pad) -> {out}", flush=True)

    T_tc = T_tcp_cam()
    H, W = 480 // DS, 640 // DS
    lo, hi = mold.lo, mold.hi
    gx = int(np.ceil((hi[0] - lo[0]) / GRID_M)) + 1
    gz = int(np.ceil((hi[2] - lo[2]) / GRID_M)) + 1

    def cell(p):
        ix = np.floor((p[:, 0] - lo[0]) / GRID_M).astype(np.int64)
        iz = np.floor((p[:, 2] - lo[2]) / GRID_M).astype(np.int64)
        ok = (ix >= 0) & (ix < gx) & (iz >= 0) & (iz < gz)
        return ix, iz, ok

    z = zarr.open(str(out / "ffs.zarr"), "w")
    zc = dict(chunks=(16, H, W), dtype="f2")
    a_dffs = z.zeros("depth_ffs", shape=(T, H, W), **zc)
    a_dnat = z.zeros("depth_native", shape=(T, H, W), **zc)
    a_sffs = z.zeros("dist_ffs", shape=(T, H, W), **zc)
    a_snat = z.zeros("dist_native", shape=(T, H, W), **zc)
    a_heat = z.zeros("heat_live", shape=(T, gz, gx), chunks=(16, gz, gx), dtype="f2")

    # Pass 1: FFS disparity for all frames (batched), and f*B fit against native depth.
    # Disparity is kept at the DS stride (all later steps use that) and cached, so a rerun of
    # the geometry with --reuse-disp skips the network.
    cache = out / "disp_ffs.npz"
    if args.reuse_disp and cache.is_file():
        c = np.load(cache)
        disp_all, fB, t_ffs = c["disp"], float(c["fB"]), float(c["t_ffs"])
        print(f"[ffs]   reusing cached disparity {cache}", flush=True)
    else:
        if ffs is None:
            raise SystemExit(f"no cached disparity at {cache}")
        t0 = time.time()
        disp_all = np.zeros((T, H, W), np.float16)
        fit = []
        B = args.batch
        for s in range(0, T, B):
            L = np.asarray(cam["infrared_1/frames"][s:s + B])
            R = np.asarray(cam["infrared_2/frames"][s:s + B])
            d = ffs(L, R)
            disp_all[s:s + B] = d[:, ::DS, ::DS]
            if s % (B * 8) == 0:
                Dn = np.asarray(cam["depth/frames"][s:s + B]) * DEPTH_SCALE
                m = (Dn > ZMIN) & (Dn < ZMAX) & (d > 1)
                if m.sum() > 1000:
                    fit.append(float(np.median(d[m] * Dn[m])))
        t_ffs = (time.time() - t0) / T
        fB = float(np.median(fit)) if fit else BASELINE_M * 390.32
        np.savez(cache, disp=disp_all, fB=fB, t_ffs=t_ffs)
    # The scraper is rigid in the camera view: pixels whose disparity barely changes over the
    # episode and that are close (> 40 px disparity ~ < 17 cm) are the tool. Drop them from
    # clouds/heatmaps (they would read as material above the mold).
    dd = disp_all[::max(1, T // 200)].astype(np.float32)
    tool_mask = (np.std(dd, axis=0) < 1.0) & (np.median(dd, axis=0) > fB / 0.17)
    tool_mask = cv2.dilate(tool_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    np.save(out / "tool_mask.npy", tool_mask)
    fx = fB / BASELINE_M
    print(f"[ffs]   FFS {t_ffs * 1000:.1f} ms/frame (batch {args.batch}); f*B fit {fB:.4f} px*m -> fx {fx:.1f}", flush=True)

    def ffs_cloud_fixture(i, T_fc):
        Z = fB / np.maximum(disp_all[i].astype(np.float32), 1e-3)
        Z[(Z < ZMIN) | (Z > ZMAX) | tool_mask | ((np.arange(0, 640, DS)[None, :] - disp_all[i]) < 0)] = np.nan
        P = backproject(Z, fx, fx, IR_CX, IR_CY).reshape(-1, 3)
        P = P[np.isfinite(P[:, 2])]
        return P @ T_fc[:3, :3].T + T_fc[:3, 3]

    def frac_close(P, D=np.eye(4), tol=0.002):
        sd, _ = mold.signed_distance(P @ D[:3, :3].T + D[:3, 3])
        return float(np.mean(np.abs(sd) < tol))

    # Global correction (fixture frame, one per episode): the mold/mesh is a few mm and ~3 deg
    # off relative to the tags. Estimated from well-converged refinements of frames with a tag
    # in view, averaged; per-frame refinement then only fixes the remaining pose noise.
    G = np.eye(4)
    if args.refine:
        from scipy.spatial.transform import Rotation as Rot
        ntag_all = np.asarray(tr["n_tags_visible"])
        cand = [i for i in range(0, T, 3) if ntag_all[min(i, len(ntag_all) - 1)] > 0]
        if len(cand) < 10:
            cand = list(range(0, T, 5))
        Ds = []
        for i in cand[:: max(1, len(cand) // 80)]:
            Tm, _ = pose_at(traj_t, traj_T, cam_t[i])
            Pw = ffs_cloud_fixture(i, Tm @ T_tc)
            if len(Pw) < 500:
                continue
            sd, apr = mold.signed_distance(Pw)
            sel = (np.abs(sd) < 0.025) & ~apr
            if sel.sum() < 500:
                continue
            sub = Pw[sel][:: max(1, sel.sum() // 6000)]
            D, _ = mold.refine(sub)
            if frac_close(sub, D) >= 0.6:
                Ds.append(D)
        if len(Ds) >= 5:
            G[:3, :3] = Rot.from_matrix(np.array([d[:3, :3] for d in Ds])).mean().as_matrix()
            G[:3, 3] = np.median(np.array([d[:3, 3] for d in Ds]), axis=0)
        g_rot = float(np.degrees(np.arccos(np.clip((np.trace(G[:3, :3]) - 1) / 2, -1, 1))))
        print(f"[ffs]   global correction from {len(Ds)} frames: t {np.round(G[:3, 3] * 1000, 1)} mm, "
              f"rot {g_rot:.2f} deg", flush=True)
    n_global = len(Ds) if args.refine else 0

    # Pass 2: depth maps, fixture-frame clouds, signed distance, heatmaps.
    v_fr = Mp4(out / "depth_ffs.mp4", W, H), Mp4(out / "depth_native.mp4", W, H)
    v_dist = Mp4(out / "dist_ffs.mp4", W, H)
    v_heat = Mp4(out / "heat_live.mp4", gx if gx % 2 == 0 else gx + 1, gz if gz % 2 == 0 else gz + 1)
    live_val = np.full((gz, gx), np.nan, np.float32)
    acc = {k: (np.zeros((gz, gx)), np.zeros((gz, gx))) for k in ("ffs", "native")}
    cloud_pts, cloud_val = [], []
    per_frame = {k: [] for k in ("valid_ffs", "valid_native", "agree_mm", "med_dist_ffs", "on_mold_ffs",
                                 "on_mold_native", "pose_dt", "med_dist_raw", "corr_t_mm", "corr_r_deg",
                                 "n_tags", "fit_frac", "used")}
    sgn_raw = []
    ntags = np.asarray(tr["n_tags_visible"])
    agree_all = []
    sgn_all = {"ffs": [], "native": []}
    t1 = time.time()
    first = {}
    for i in range(T):
        Tm, pdt = pose_at(traj_t, traj_T, cam_t[i])
        T_fc = G @ Tm @ T_tc
        Zf = fB / np.maximum(disp_all[i].astype(np.float32), 1e-3)
        xs = np.arange(0, 640, DS)[None, :]
        invis = (xs - disp_all[i]) < 0  # no right-view overlap
        Zf[invis | (Zf < ZMIN) | (Zf > ZMAX)] = np.nan
        Zn = np.asarray(cam["depth/frames"][i, ::DS, ::DS]).astype(np.float32) * DEPTH_SCALE
        Zn[(Zn < ZMIN) | (Zn > ZMAX)] = np.nan
        Zf_full, Zn_full = Zf.copy(), Zn.copy()  # for display / sensor agreement (tool kept)
        Zf[tool_mask] = np.nan
        Zn[tool_mask] = np.nan
        per_frame["n_tags"].append(float(ntags[min(i, len(ntags) - 1)]))
        # Pose refinement against the mesh (FFS cloud), shared by FFS and native.
        Pc = backproject(Zf, fx, fx, IR_CX, IR_CY).reshape(-1, 3)
        Pc = Pc[np.isfinite(Pc[:, 2])]
        Pw0 = Pc @ T_fc[:3, :3].T + T_fc[:3, 3]
        sd0, apr0 = mold.signed_distance(Pw0) if len(Pw0) else (np.zeros(0), np.zeros(0, bool))
        near = (np.abs(sd0) < 0.025) & ~apr0
        if near.sum() > 50:
            sgn_raw.append(sd0[near][:: max(1, near.sum() // 3000)] * 1000)
            per_frame["med_dist_raw"].append(float(np.median(sd0[near]) * 1000))
        else:
            per_frame["med_dist_raw"].append(float("nan"))
        Dcorr = np.eye(4)
        if args.refine and near.sum() > 500:
            sub = Pw0[near][:: max(1, near.sum() // 6000)]
            Dcorr, _ = mold.refine(sub)
            ang = np.degrees(np.arccos(np.clip((np.trace(Dcorr[:3, :3]) - 1) / 2, -1, 1)))
            shift = np.linalg.norm(Dcorr[:3, :3] @ sub.mean(0) + Dcorr[:3, 3] - sub.mean(0)) * 1000
            if ang > args.max_corr_deg or shift > args.max_corr_mm or frac_close(sub, Dcorr) <= frac_close(sub):
                Dcorr = np.eye(4)  # implausible or no better: keep the (globally corrected) tag pose
                ang = shift = float("nan")
        else:
            ang = shift = float("nan")
        per_frame["corr_t_mm"].append(float(shift))
        per_frame["corr_r_deg"].append(float(ang))
        T_fc = Dcorr @ T_fc
        a_dffs[i] = Zf_full
        a_dnat[i] = Zn_full
        both = np.isfinite(Zf_full) & np.isfinite(Zn_full)
        if both.sum() > 100:
            e = (Zf_full - Zn_full)[both] * 1000
            agree_all.append(e[:: max(1, e.size // 2000)])
            per_frame["agree_mm"].append(float(np.median(np.abs(e))))
        else:
            per_frame["agree_mm"].append(float("nan"))
        per_frame["valid_ffs"].append(float(np.isfinite(Zf_full).mean()))
        per_frame["valid_native"].append(float(np.isfinite(Zn_full).mean()))
        per_frame["pose_dt"].append(float(pdt))

        dist_maps = {}
        med_ffs = float("nan")
        frame_ok = False
        for key, Z in (("ffs", Zf), ("native", Zn)):
            P = backproject(Z, fx, fx, IR_CX, IR_CY).reshape(-1, 3)
            ok = np.isfinite(P[:, 2])
            Pw = P[ok] @ T_fc[:3, :3].T + T_fc[:3, 3]
            sd, apr = mold.signed_distance(Pw)
            sd_mm = sd * 1000
            dm = np.full(H * W, np.nan, np.float32)
            dm[np.flatnonzero(ok)] = sd_mm
            dist_maps[key] = dm.reshape(H, W)
            on = (np.abs(sd_mm) < ON_MOLD_MM) & ~apr
            per_frame[f"on_mold_{key}"].append(float(on.sum()) / (H * W))
            if on.sum() == 0:
                if key == "ffs":
                    frame_ok = False
                continue
            if key == "ffs":
                fit_frac = float(np.mean(np.abs(sd_mm[on]) < 2.0))
                per_frame["fit_frac"].append(fit_frac)
                frame_ok = fit_frac >= args.min_frame_fit
            if not frame_ok:  # pose did not converge: show in the videos, keep out of maps
                continue
            sgn_all[key].append(sd_mm[on][:: max(1, on.sum() // 3000)])
            ix, iz, okc = cell(Pw[on])
            ix, iz, vals = ix[okc], iz[okc], sd_mm[on][okc]
            s_, c_ = acc[key]
            np.add.at(s_, (iz, ix), vals)
            np.add.at(c_, (iz, ix), 1)
            if key == "ffs":
                med_ffs = float(np.median(sd_mm[on]))
                # live map: the newest observation of each cell overwrites it (what a policy would see)
                fs, fc = np.zeros((gz, gx)), np.zeros((gz, gx))
                np.add.at(fs, (iz, ix), vals)
                np.add.at(fc, (iz, ix), 1)
                m = fc > 0
                live_val[m] = (fs[m] / fc[m]).astype(np.float32)
                # fused cloud for the 3D view (5 mm voxels)
                cloud_pts.append(Pw[on][okc][::8].astype(np.float32))
                cloud_val.append(vals[::8].astype(np.float32))
        per_frame["med_dist_ffs"].append(med_ffs)
        per_frame["used"].append(float(frame_ok))
        if len(per_frame["fit_frac"]) < i + 1:
            per_frame["fit_frac"].append(float("nan"))
        a_sffs[i] = dist_maps["ffs"]
        a_snat[i] = dist_maps["native"]
        a_heat[i] = live_val
        f_ffs, f_nat = colorize(Zf_full, *DEPTH_CLIM), colorize(Zn_full, *DEPTH_CLIM)
        f_dist = diverging(dist_maps["ffs"], *DIST_CLIM)
        hv = heat_rgb(live_val)  # top-down: +X right, +Z (operator side) down
        hv = np.pad(hv, ((0, v_heat_h(gz) - gz), (0, v_heat_h(gx) - gx), (0, 0)), constant_values=255)
        if i == 0:
            first = dict(f_ffs=f_ffs, f_nat=f_nat, f_dist=f_dist, hv=hv)
            for _ in range(pad):  # rgb_0 starts with `pad` copies of the first frame
                v_fr[0].write(f_ffs); v_fr[1].write(f_nat); v_dist.write(f_dist); v_heat.write(hv)
        v_fr[0].write(f_ffs); v_fr[1].write(f_nat); v_dist.write(f_dist); v_heat.write(hv)
        if i % 200 == 0:
            print(f"[ffs]   frame {i}/{T}", flush=True)
    for v in (*v_fr, v_dist, v_heat):
        v.close()
    t_geo = (time.time() - t1) / T

    heat = {}
    for key, (s_, c_) in acc.items():
        h = np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan).astype(np.float32)
        heat[key] = h
        np.save(out / f"heat_{key}.npy", h)
        np.save(out / f"heat_{key}_count.npy", c_.astype(np.int32))
        cv2.imwrite(str(out / f"heat_{key}.png"), cv2.resize(heat_rgb(h)[:, :, ::-1], None, fx=3, fy=3,
                                                              interpolation=cv2.INTER_NEAREST))
    z.attrs.update(dict(fB=fB, fx=fx, cx=IR_CX, cy=IR_CY, baseline_m=BASELINE_M, ds=DS, pad=pad, stem=stem,
                        grid_m=GRID_M, grid_lo=lo.tolist(), grid_shape=[gz, gx], heat_clim=HEAT_CLIM,
                        dist_clim=DIST_CLIM, depth_clim=DEPTH_CLIM, model=args.model, valid_iters=args.valid_iters, refine=bool(args.refine)))
    for k, vlist in per_frame.items():
        z.array(f"frame_{k}", np.asarray(vlist, np.float32), overwrite=True)

    if cloud_pts:  # fuse into 4 mm voxels: mean position + mean signed distance
        P = np.concatenate(cloud_pts)
        V = np.concatenate(cloud_val)
        _, inv, cnt = np.unique(np.floor(P / 0.004).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        Ps = np.zeros((len(cnt), 3)); np.add.at(Ps, inv, P)
        Vs = np.zeros(len(cnt)); np.add.at(Vs, inv, V)
        keep = cnt >= 3
        np.savez(out / "cloud.npz", points=(Ps / cnt[:, None])[keep].astype(np.float32),
                 dist_mm=(Vs / cnt)[keep].astype(np.float32), count=cnt[keep].astype(np.int32))

    agree = np.concatenate(agree_all) if agree_all else np.zeros(1)
    def pct(x):
        x = np.concatenate(x) if x else np.zeros(1)
        return {f"p{p}": float(np.percentile(x, p)) for p in (5, 25, 50, 75, 95)}
    def cov(h):
        return float(np.isfinite(h).sum())
    stats = dict(
        dataset=ds_dir.name, episode=idx, stem=stem, frames=T, pad=pad, model=args.model, valid_iters=args.valid_iters,
        ffs_ms_per_frame=t_ffs * 1000, geom_ms_per_frame=t_geo * 1000, fB_fit=fB, fx_est=fx,
        valid_frac_ffs=float(np.mean(per_frame["valid_ffs"])), valid_frac_native=float(np.mean(per_frame["valid_native"])),
        on_mold_frac_ffs=float(np.mean(per_frame["on_mold_ffs"])), on_mold_frac_native=float(np.mean(per_frame["on_mold_native"])),
        ffs_minus_native_mm=dict(median=float(np.median(agree)), mad=float(np.median(np.abs(agree - np.median(agree)))),
                                 p10=float(np.percentile(agree, 10)), p90=float(np.percentile(agree, 90))),
        signed_dist_mm_ffs=pct(sgn_all["ffs"]), signed_dist_mm_native=pct(sgn_all["native"]),
        frame_median_dist_ffs_std_mm=float(np.nanstd(per_frame["med_dist_ffs"])),
        signed_dist_mm_raw_tag_pose=pct(sgn_raw),  # NB: "raw" = tag pose + global correction, before per-frame refinement
        frame_median_dist_raw_mm=dict(tag_visible=float(np.nanmedian(np.where(np.array(per_frame["n_tags"]) > 0, per_frame["med_dist_raw"], np.nan))),
                                      no_tag=float(np.nanmedian(np.where(np.array(per_frame["n_tags"]) == 0, per_frame["med_dist_raw"], np.nan))),
                                      frac_frames_with_tag=float(np.mean(np.array(per_frame["n_tags"]) > 0))),
        global_corr_frames=n_global, global_corr_t_mm=(G[:3, 3] * 1000).round(2).tolist(),
        global_corr_rotvec_deg=np.degrees(__import__("scipy.spatial.transform", fromlist=["Rotation"]).Rotation.from_matrix(G[:3, :3]).as_rotvec()).round(3).tolist(),
        refine=bool(args.refine), corr_t_mm_median=float(np.nanmedian(per_frame["corr_t_mm"])) if args.refine else None,
        corr_r_deg_median=float(np.nanmedian(per_frame["corr_r_deg"])) if args.refine else None,
        corr_rejected_frac=float(np.mean(np.isnan(per_frame["corr_t_mm"]))) if args.refine else None,
        tool_mask_frac=float(tool_mask.mean()),
        min_frame_fit=args.min_frame_fit, frames_used_frac=float(np.mean(per_frame["used"])),
        heat_cells_ffs=cov(heat["ffs"]), heat_cells_native=cov(heat["native"]),
        max_pose_dt_s=float(np.max(per_frame["pose_dt"])),
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def v_heat_h(n):
    return n if n % 2 == 0 else n + 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", required=True, help="dataset folder with zarr/, tag_traj/, acp_replay_buffer.zarr")
    p.add_argument("--episodes", type=int, nargs="+", required=True, help="acp episode indices")
    p.add_argument("--out-root", default=DEFAULT_OUT)
    p.add_argument("--mold", default=DEFAULT_MOLD)
    p.add_argument("--ffs-repo", default=str(DEFAULT_FFS_REPO))
    p.add_argument("--model", default="23-36-37", help="weights/<model>/ (23-36-37 best, 20-30-48 fastest)")
    p.add_argument("--valid-iters", type=int, default=8)
    p.add_argument("--max-disp", type=int, default=192)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--no-refine", dest="refine", action="store_false",
                   help="use the tag pose as is (no damped point-to-plane correction against the mesh)")
    p.add_argument("--max-corr-deg", type=float, default=8.0, help="per-frame, after the global correction")
    p.add_argument("--max-corr-mm", type=float, default=40.0)
    p.add_argument("--min-frame-fit", type=float, default=0.5,
                   help="frames feed the heatmap/cloud only if this share of on-mold points is within 2 mm "
                        "after alignment (0 = all frames)")
    p.add_argument("--reuse-disp", action="store_true", help="reuse <out>/disp_ffs.npz (geometry-only rerun)")
    args = p.parse_args()
    ffs = None
    if not args.reuse_disp:
        ffs = FFS(Path(args.ffs_repo), args.model, args.valid_iters, args.max_disp)
    mold = Mold(args.mold)
    for idx in args.episodes:
        process_episode(Path(args.dataset_dir), idx, ffs, mold, Path(args.out_root), args)


if __name__ == "__main__":
    main()
