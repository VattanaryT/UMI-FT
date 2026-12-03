"""Approach A core: robust mold alignment + mold-surface parameterisation.

Reuses ffs_episode.py (FFS cache layout, Mold, camera model) without modifying it.

Pieces:
  EpisodeData     disparity cache + tag pose -> per-frame camera clouds (tool masked)
  RobustMold      ffs_episode.Mold + closest-point helper, annealed Tukey point-to-plane
                  refinement, and the original Huber refinement (for before/after numbers)
  SurfaceParam    (u, s) surface coordinates: u = fixture x (stringer axis), s = arc length
                  of the hat cross-section (fixture z,y profile). 2 mm cells are uniform on
                  the walls/fillets, unlike the top-down X-Z grid.
  align_frame     per-frame alignment (robust, + multi-start fallback)
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ffs_episode as fe  # noqa: E402

PROTO = Path(fe.DEFAULT_OUT)
OUT_A = Path(os.environ.get("A_OUT_ROOT", str(PROTO / "defects" / "A")))  # outputs (align.zarr etc.)
DISP_CACHE = PROTO / "defects" / "A" / "disp_cache"  # FFS disparity cache (shared)
DATASETS = Path("/mnt/data/umidata/ft/datasets")
H, W = 480 // fe.DS, 640 // fe.DS
FIT_TOL = 0.002          # m, "within 2 mm" (same as --min-frame-fit criterion)
MIN_FIT = 0.5            # converged if this share of on-mold points is within FIT_TOL
CELL = 0.002             # m, surface grid cell
MAX_CORR_DEG, MAX_CORR_MM = 8.0, 40.0


# ---------------------------------------------------------------------------- data
def disp_cache_path(ds_name: str, idx: int, stem: str) -> Path:
    for root in (PROTO / ds_name, DISP_CACHE / ds_name):
        p = root / f"ep{idx:03d}_{stem}" / "disp_ffs.npz"
        if p.is_file():
            return p
    raise FileNotFoundError(f"no disparity cache for {ds_name} ep{idx}")


class EpisodeData:
    def __init__(self, ds_name: str, idx: int):
        ds = DATASETS / ds_name
        unified = sorted(glob.glob(str(ds / "zarr" / "*_unified.zarr")))
        self.ds_name, self.idx = ds_name, idx
        self.stem = Path(unified[idx]).name.replace("_unified.zarr", "")
        self.key = f"{ds_name}/ep{idx:03d}_{self.stem}"
        self.u = zarr.open(unified[idx], "r")
        cam = self.u["camera"]
        self.T = cam["infrared_1/frames"].shape[0]
        acp = zarr.open(str(ds / "acp_replay_buffer.zarr"), "r")
        self.pad = acp["data"][f"episode_{idx}"]["rgb_0"].shape[0] - self.T
        assert self.pad >= 0
        tr = np.load(ds / "tag_traj" / f"{self.stem}_ee_master.npz", allow_pickle=True)
        self.traj_t, self.traj_T = tr["timestamp_sec_unified"], tr["T_master_tcp"]
        self.ntags = np.asarray(tr["n_tags_visible"])
        self.cam_t = np.asarray(cam["infrared_1/timestamp_sec_unified"][:])
        c = np.load(disp_cache_path(ds_name, idx, self.stem))
        self.disp, self.fB = c["disp"], float(c["fB"])
        self.fx = self.fB / fe.BASELINE_M
        dd = self.disp[:: max(1, self.T // 200)].astype(np.float32)
        tm = (np.std(dd, axis=0) < 1.0) & (np.median(dd, axis=0) > self.fB / 0.17)
        import cv2
        self.tool_mask = cv2.dilate(tm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        self.T_tc = fe.T_tcp_cam()
        v, uu = np.mgrid[0:H, 0:W]
        self.rays = np.stack([(uu * fe.DS - fe.IR_CX) / self.fx, (v * fe.DS - fe.IR_CY) / self.fx,
                              np.ones_like(uu, float)], -1)  # (H,W,3), z = 1

    def ntag(self, i):
        return float(self.ntags[min(i, len(self.ntags) - 1)])

    def depth(self, i, tool=True):
        Z = self.fB / np.maximum(self.disp[i].astype(np.float32), 1e-3)
        xs = np.arange(0, 640, fe.DS)[None, :]
        Z[((xs - self.disp[i]) < 0) | (Z < fe.ZMIN) | (Z > fe.ZMAX)] = np.nan
        if tool:
            Z[self.tool_mask] = np.nan
        return Z

    def cloud_cam(self, Z):
        """depth (H,W) -> camera points (N,3) and flat pixel indices (N,)."""
        ok = np.isfinite(Z).ravel()
        P = (self.rays * Z[..., None]).reshape(-1, 3)[ok]
        return P, np.flatnonzero(ok)

    def tag_pose(self, i):
        Tm, _ = fe.pose_at(self.traj_t, self.traj_T, self.cam_t[i])
        return Tm @ self.T_tc

    def rgb(self, i):
        """camera/color frame nearest in time to IR frame i, (480,640,3) RGB."""
        col = self.u["camera/color"]
        if not hasattr(self, "_ct"):
            self._ct = np.asarray(col["timestamp_sec_unified"][:])
        j = int(np.clip(np.searchsorted(self._ct, self.cam_t[i]), 0, len(self._ct) - 1))
        return np.asarray(col["frames"][j])


def xf(P, T):
    return P @ T[:3, :3].T + T[:3, 3]


def rot_deg(T):
    return float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))))


def se3_step(x, c):
    w_, t_ = x[:3], x[3:]
    th = np.linalg.norm(w_)
    K = np.array([[0, -w_[2], w_[1]], [w_[2], 0, -w_[0]], [-w_[1], w_[0], 0]])
    R = np.eye(3) + (np.sin(th) / th if th > 1e-12 else 1.0) * K + \
        ((1 - np.cos(th)) / th ** 2 if th > 1e-12 else 0.5) * K @ K
    S = np.eye(4)
    S[:3, :3] = R
    S[:3, 3] = c + t_ - R @ c
    return S


# ---------------------------------------------------------------------------- mold
class RobustMold(fe.Mold):
    def closest(self, pts):
        q = self.scene.compute_closest_points(self.o3d.core.Tensor(pts.astype(np.float32)))
        cp = q["points"].numpy().astype(np.float64)
        pid = q["primitive_ids"].numpy().astype(np.int64)
        n = self.face_n[pid].astype(np.float64)
        diff = pts - cp
        sd = np.sign((diff * n).sum(1)) * np.linalg.norm(diff, axis=1)
        return sd, cp, n, self.face_apron[pid]

    def refine_tukey(self, pts, D=None, scales_mm=(20.0, 10.0, 6.0, 4.0, 3.0), iters=3, damping=1e-2, min_pts=150,
                     offset=None):
        """Annealed Tukey-biweight point-to-plane GN. Residuals beyond c get exactly zero weight,
        so a raised defect (bridge, ridge) does not pull the pose once c is below its height.
        ``offset(cp) -> m`` (optional) shifts the target surface along the normal (e.g. the learned
        per-location baseline), i.e. aligns to mesh + baseline instead of the bare mesh.
        Same damping as ffs_episode.Mold.refine (keeps the sliding direction along the
        stringer axis at zero). Returns (D, n_inliers)."""
        D = np.eye(4) if D is None else D.copy()
        c = pts.mean(0)
        ninl = 0
        for sc in scales_mm:
            cs = sc / 1000
            for _ in range(iters):
                p = xf(pts, D)
                sd, cp, n, apr = self.closest(p)
                r = ((p - cp) * n).sum(1)
                if offset is not None:
                    r = r - offset(cp)
                u = r / cs
                m = (np.abs(u) < 1) & ~apr
                ninl = int(m.sum())
                if ninl < min_pts:
                    return D, ninl
                w = (1 - u[m] ** 2) ** 2
                pc, nn, rr = p[m] - c, n[m], r[m]
                J = np.hstack([np.cross(pc, nn), nn])
                A = (J * w[:, None]).T @ J
                b = (J * w[:, None]).T @ rr
                lam = damping * np.trace(A) / 6
                x = -np.linalg.solve(A + lam * np.eye(6), b)
                D = se3_step(x, c) @ D
                if np.linalg.norm(x) < 1e-6:
                    break
        return D, ninl

    def frac_close(self, P, D=np.eye(4), tol=FIT_TOL, on_mm=fe.ON_MOLD_MM):
        """--min-frame-fit criterion: share of on-mold (|sd| < 15 mm, not apron) points within tol."""
        sd, _, _, apr = self.closest(xf(P, D))
        on = (np.abs(sd) < on_mm / 1000) & ~apr
        return float(np.mean(np.abs(sd[on]) < tol)) if on.any() else 0.0


# ---------------------------------------------------------------------------- surface param
class SurfaceParam:
    """(u, s): u = fixture x, s = arc length along the hat profile y(z) (median over x)."""

    def __init__(self, mold: RobustMold, field_path=fe.DEFAULT_MOLD):
        d = np.load(field_path)
        v, ap = d["vertices"], d["is_apron"]
        v = v[~ap]
        dz = 0.0005
        zb = np.arange(v[:, 2].min(), v[:, 2].max() + dz, dz)
        idx = np.clip(((v[:, 2] - zb[0]) / dz).astype(int), 0, len(zb) - 1)
        y = np.full(len(zb), np.nan)
        for k in np.unique(idx):
            y[k] = np.median(v[idx == k, 1])
        ok = np.isfinite(y)
        y = np.interp(zb, zb[ok], y[ok])
        from scipy.ndimage import uniform_filter1d
        y = uniform_filter1d(y, 5)
        ds = np.sqrt(dz ** 2 + np.diff(y) ** 2)
        self.zb, self.yb = zb, y
        self.sb = np.concatenate([[0], np.cumsum(ds)])
        self.u0, self.u1 = float(mold.lo[0]), float(mold.hi[0])
        self.nu = int(np.ceil((self.u1 - self.u0) / CELL)) + 1
        self.ns = int(np.ceil(self.sb[-1] / CELL)) + 1
        self.shape = (self.ns, self.nu)  # rows = s (operator side z+ down), cols = x
        # signed profile curvature (1/m) of the height h = -y: > 0 = concave (valley, fillet at
        # the wall base), < 0 = convex. From the smoothed profile (field curv_tensor is too smooth).
        from scipy.ndimage import gaussian_filter1d
        hh = gaussian_filter1d(-y, 6)
        d1, d2 = np.gradient(hh, dz), np.gradient(np.gradient(hh, dz), dz)
        self.kappa = d2 / (1 + d1 ** 2) ** 1.5

    def s_of_z(self, z):
        return np.interp(z, self.zb, self.sb)

    def cells(self, cp):
        """closest points on mesh (N,3) -> flat cell index (N,), -1 outside."""
        iu = np.floor((cp[:, 0] - self.u0) / CELL).astype(np.int64)
        is_ = np.floor(self.s_of_z(cp[:, 2]) / CELL).astype(np.int64)
        ok = (iu >= 0) & (iu < self.nu) & (is_ >= 0) & (is_ < self.ns)
        return np.where(ok, is_ * self.nu + iu, -1)

    def concave_fillets_s(self, thresh=15.0):
        """[(s, z, span)] (m) of concave fillets: runs with profile curvature > thresh (1/m),
        centred on the curvature peak. The two wall-base fillets of the hat."""
        m = self.kappa > thresh
        out = []
        idx = np.flatnonzero(m)
        if len(idx):
            for run in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1):
                if self.sb[run[-1]] - self.sb[run[0]] >= 0.012:
                    k = run[np.argmax(self.kappa[run])]
                    out.append((float(self.sb[k]), float(self.zb[k]), float(self.sb[run[-1]] - self.sb[run[0]])))
        return out


def baseline_offset(sp, Bm):
    """offset function (m) for refine_tukey from a (ns,nu) mold baseline in mm (NaN -> 0)."""
    flat = np.nan_to_num(Bm).ravel() / 1000

    def f(cp):
        c = sp.cells(cp)
        return np.where(c >= 0, flat[np.maximum(c, 0)], 0.0)
    return f


# ---------------------------------------------------------------------------- alignment
def global_correction(ep: EpisodeData, mold: RobustMold, method: str):
    """One rigid correction per episode, as ffs_episode.py, with either refine."""
    from scipy.spatial.transform import Rotation as Rot
    T = ep.T
    cand = [i for i in range(0, T, 3) if ep.ntag(i) > 0]
    if len(cand) < 10:
        cand = list(range(0, T, 5))
    Ds = []
    for i in cand[:: max(1, len(cand) // 80)]:
        Pc, _ = ep.cloud_cam(ep.depth(i))
        if len(Pc) < 500:
            continue
        Pw = xf(Pc, ep.tag_pose(i))
        sd, apr = mold.signed_distance(Pw)
        sel = (np.abs(sd) < 0.025) & ~apr
        if sel.sum() < 500:
            continue
        sub = Pw[sel][:: max(1, sel.sum() // 6000)]
        D = mold.refine(sub)[0] if method == "huber" else mold.refine_tukey(sub)[0]
        if mold.frac_close(sub, D) >= 0.6:
            Ds.append(D)
    G = np.eye(4)
    if len(Ds) >= 5:
        G[:3, :3] = Rot.from_matrix(np.array([d[:3, :3] for d in Ds])).mean().as_matrix()
        G[:3, 3] = np.median(np.array([d[:3, 3] for d in Ds]), axis=0)
    return G, len(Ds)


def _plausible(D, P):
    c = P.mean(0)
    shift = np.linalg.norm(xf(c[None], D)[0] - c) * 1000
    return rot_deg(D) <= MAX_CORR_DEG and shift <= MAX_CORR_MM


def align_standard(Pw0, mold: RobustMold, method: str):
    """ffs_episode per-frame step (gated subsample, accept only if plausible and better)."""
    sd0, apr0 = mold.signed_distance(Pw0)
    near = (np.abs(sd0) < 0.025) & ~apr0
    if near.sum() <= 500:
        return np.eye(4)
    sub = Pw0[near][:: max(1, near.sum() // 6000)]
    D = mold.refine(sub)[0] if method == "huber" else mold.refine_tukey(sub)[0]
    if not _plausible(D, sub) or mold.frac_close(sub, D) <= mold.frac_close(sub):
        return np.eye(4)
    return D


def perturbation_seeds():
    """Cheap multi-start set (fixture frame, about the cloud centroid): +-normal-ish (y) and
    across-stringer (z) shifts, and small roll about the stringer axis (x)."""
    from scipy.spatial.transform import Rotation as Rot
    seeds = []
    for dy in (-8, 8):
        seeds.append((np.zeros(3), np.array([0, dy, 0]) / 1000))
    for dz in (-8, 8):
        seeds.append((np.zeros(3), np.array([0, 0, dz]) / 1000))
    for rx in (-4, 4):
        seeds.append((np.radians([rx, 0, 0]), np.zeros(3)))
    for ry in (-4, 4):
        seeds.append((np.radians([0, ry, 0]), np.zeros(3)))
    out = []
    for rv, t in seeds:
        S = np.eye(4)
        S[:3, :3] = Rot.from_rotvec(rv).as_matrix()
        S[:3, 3] = t
        out.append(S)
    return out


def _about(S, c):
    """S given as rotation about c + translation -> 4x4 in world."""
    T = np.eye(4)
    T[:3, :3] = S[:3, :3]
    T[:3, 3] = c - S[:3, :3] @ c + S[:3, 3]
    return T


def align_fallback(Pw0, mold: RobustMold, seeds, rng):
    """Multi-start: each seed (4x4 correction) -> short Tukey refine on a 2500-pt random subsample
    of the whole cloud (no initial gate, so seeds can recover badly-off frames); score = number
    of points within 2 mm; the winner gets the full refine. Returns best D (or identity)."""
    n = len(Pw0)
    if n < 500:
        return np.eye(4), 0.0
    sub = Pw0[rng.choice(n, min(n, 2500), replace=False)]
    best, best_score = np.eye(4), -1
    for S in seeds:
        D, ninl = mold.refine_tukey(sub, S, scales_mm=(15.0, 8.0, 4.0), iters=2)
        if not _plausible(D, sub):
            continue
        sd, _, _, apr = mold.closest(xf(sub, D))
        score = int(((np.abs(sd) < FIT_TOL) & ~apr).sum())
        if score > best_score:
            best, best_score = D, score
    if best_score < 0:
        return np.eye(4), 0.0
    # final: gated refine from the winner
    sd, apr = mold.signed_distance(xf(Pw0, best))
    near = (np.abs(sd) < 0.010) & ~apr
    if near.sum() > 300:
        s2 = Pw0[near][:: max(1, near.sum() // 6000)]
        D, _ = mold.refine_tukey(s2, best, scales_mm=(6.0, 4.0, 3.0), iters=3)
        if _plausible(D, s2):
            best = D
    return best, best_score
