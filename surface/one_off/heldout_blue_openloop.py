#!/usr/bin/env python3
"""Open loop of liftos and r1rel on blue episodes 1-5.

New files only, under the held-out field dir. The field is the frames_pca_r020
style: 20 mm smoothed normals, t1 along the mold PCA long axis.
δn < 0 is press, same step as the episode 9 open loop.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "surface"
sys.path[:0] = [
    str(SCRIPTS),
    str(ROOT / "PyriteML"),
    str(ROOT / "PyriteConfig"),
    str(ROOT / "PyriteUtility"),
    str(ROOT),
]

PLY = Path(
    "/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/mold_registration/mold_in_traj.ply"
)
ACP = Path("/mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr")
CKPT = {
    "liftos": Path(
        "/mnt/data/umidata/ft/training_outputs/oct_v35_h4s_r4vt_field_v2n_v3r_liftos/latest.ckpt"
    ),
    "r1rel": Path(
        "/mnt/data/umidata/ft/training_outputs/oct_v35_h4s_odom_r1rel_valtopk/"
        "checkpoints/epoch=0025-val_loss=0.032.ckpt"
    ),
}
EPISODES = (1, 2, 3, 4, 5)
META_SRC = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_scanner_v2_fixb/shared/fixb_meta.json"
)
OUT = Path("/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020")
FIELD = OUT / "fixb_field.npz"
FRAMES = OUT / "frames_pca_r020.npz"
SIDE = OUT / "fixb_smooth_frames.npz"
EXEC_H = 6
LABEL = "approximate: no fixture tag, ~9 mm registration"


def build_field(tcp: np.ndarray) -> None:
    if FIELD.exists() or FRAMES.exists():
        raise SystemExit(f"refusing to overwrite {FIELD}")
    import open3d as o3d
    from scipy.spatial import cKDTree

    from surface.field.field_v2 import mold_frame, reorient
    from surface.field.fixb_field import orthonormal_frames
    from surface.field.fixb_smooth_field import smooth_normals, vertex_areas

    mesh = o3d.io.read_triangle_mesh(str(PLY))
    mesh.compute_vertex_normals()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    outward = smooth_normals(vertices, normals, vertex_areas(vertices, faces), 0.02)
    probe = tcp[:500]
    _, nn = cKDTree(vertices).query(probe)
    if float(np.median(np.sum((probe - vertices[nn]) * outward[nn], axis=1))) < 0.0:
        outward = -outward
    _, axes = mold_frame(vertices, np.zeros(len(vertices), dtype=bool))
    frames = reorient(orthonormal_frames(np.broadcast_to(axes[:, 0], outward.shape).copy(), -outward), axes)
    OUT.mkdir(parents=True)
    np.savez_compressed(
        FIELD,
        vertices=vertices.astype(np.float32),
        faces=faces,
        normals=outward.astype(np.float32),
        frames=frames.astype(np.float32),
        # ponytail: mold_geom is sd + normal + rot6d. Curvature is not in that pack.
        curv_tensor=np.zeros((len(vertices), 3, 3), dtype=np.float32),
        is_apron=np.zeros(len(vertices), dtype=bool),
    )
    blob = dict(frames=frames.astype(np.float32), radius_m=np.float32(0.02))
    np.savez(FRAMES, **blob)
    np.savez(SIDE, **blob)
    meta = json.loads(META_SRC.read_text())
    meta["note"] = "blue mold_in_traj.ply, frames_pca_r020. R_off copied from the training meta."
    (OUT / "fixb_meta.json").write_text(json.dumps(meta, indent=2))
    (OUT / "axes.json").write_text(json.dumps({"axes": np.round(axes, 4).tolist()}))
    check = frames.astype(np.float64)
    err = np.linalg.norm(np.einsum("nji,njk->nik", check, check) - np.eye(3), axis=(1, 2))
    assert float(err.max()) < 1e-5
    assert float(np.load(FRAMES)["radius_m"]) == 0.02
    print(f"[field] {len(vertices)} verts, t1 dot long {float(np.mean(frames[:, :, 0] @ axes[:, 0])):.3f}", flush=True)


def _sign_check() -> None:
    """δn < 0 presses. Same step as score_open._at: +δn moves along -frame_z (outward)."""
    inward = np.array([0.0, 0.0, 1.0])
    outward = -inward
    press = -0.004 * outward
    hover = 0.010 * outward
    if press[2] <= 0.0 or hover[2] >= 0.0:
        raise RuntimeError("δn sign does not match the ep9 open-loop step")


def _tail(obs: dict, ends: dict) -> dict:
    out = {}
    for key, data in obs.items():
        if key not in ends:
            continue
        out[key] = np.asarray(data[: ends[key]])
    return out


def _extent_mm(xyz: np.ndarray) -> float:
    span = (np.asarray(xyz).max(0) - np.asarray(xyz).min(0)) * 1000.0
    return float(span.max())


def _score(pred_t, pred_dn, pred_xyz, demo_xyz, fn_abs, force, force_t) -> dict:
    contact = fn_abs >= 5.0
    implied = np.minimum(np.abs(pred_dn) * 3000.0, 25.0)
    err = np.abs(implied - fn_abs)
    use = err[contact]
    raw_drops = force_t[1:][(force[:-1] >= 5.0) & (force[1:] < 5.0)]
    drops = []
    for td in raw_drops:
        if not drops or float(td) - drops[-1] > 0.3:
            drops.append(float(td))
    hit = 0
    for td in drops:
        near = np.abs(pred_t - td) <= 0.3
        if np.any(near) and np.any(pred_dn[near] > 0.0):
            hit += 1
    return {
        "n_contact": int(contact.sum()),
        "force_err_median_n": None if use.size == 0 else round(float(np.median(use)), 2),
        "force_err_p90_n": None if use.size == 0 else round(float(np.percentile(use, 90)), 2),
        "hover_frac": None if contact.sum() == 0 else round(float(np.mean(pred_dn[contact] > 0.0)), 3),
        "lift_recall": None if len(drops) == 0 else round(hit / len(drops), 3),
        "n_lifts": int(len(drops)),
        "pred_extent_mm": round(_extent_mm(pred_xyz), 1),
        "demo_extent_mm": round(_extent_mm(demo_xyz), 1),
    }


def _check_score() -> None:
    dn = np.array([-0.002, 0.001, -0.02])
    fn = np.array([6.0, 10.0, 20.0])
    got = np.abs(np.minimum(np.abs(dn) * 3000.0, 25.0) - fn)
    if not np.allclose(got, [0.0, 7.0, 5.0]):
        raise RuntimeError(got)
    row = _score(
        np.array([0.0, 0.2]),
        np.array([-0.002, 0.004]),
        np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        np.array([6.0, 1.0]),
        np.array([8.0, 1.0]),
        np.array([0.0, 0.2]),
    )
    if row["hover_frac"] != 0.0 or row["lift_recall"] != 1.0 or row["n_lifts"] != 1:
        raise RuntimeError(row)


def _episode(zroot, episode: int):
    ep = zroot[f"episode_{episode}"]
    pose = np.asarray(ep["ts_pose_fb_0"], dtype=np.float64)
    return {
        "pose": pose,
        "robot_t": np.asarray(ep["robot_time_stamps_0"]).reshape(-1),
        "rgb_t": np.asarray(ep["rgb_time_stamps_0"]).reshape(-1),
        "wrench": np.asarray(ep["wrench_left_0"], dtype=np.float64),
        "wrench_t": np.asarray(ep["wrench_time_stamps_0"]).reshape(-1),
        "rgb": np.asarray(ep["rgb_0"]),
    }


def _forces(R_tool, position, wrench, wrench_t, robot_t, field):
    queried = field.query(position)
    outward = np.asarray(queried["n_out"])
    j = np.searchsorted(wrench_t, robot_t, side="left").clip(0, len(wrench_t) - 1)
    world_f = np.einsum("nij,nj->ni", R_tool, wrench[j, :3])
    fn = np.abs(np.einsum("ni,ni->n", world_f, outward))
    force = np.linalg.norm(wrench[:, :3], axis=1)
    return queried, fn, force


def _predict(controller, obs, need, device, replans, ids):
    import torch

    preds = [None] * len(ids)
    for n, (index, rgb_i, _robot_i, ends) in enumerate(replans):
        window = _tail(obs, ends)
        if "depth_0" in need and "depth_0" not in window:
            window["depth_0"] = np.zeros((ends["depth_0"], 224, 224, 3), dtype=np.float32)
        sampled = controller.sample_sparse_obs(window)
        policy_obs, _base = controller.preprocess_policy_obs(sampled)
        batched = {
            "sparse": {
                k: torch.from_numpy(np.asarray(v))[None].to(device) for k, v in policy_obs.items()
            }
        }
        with torch.no_grad():
            result = controller.policy.predict_action(batched)
        action = result["sparse"][0].detach().cpu().numpy() if result.get("sparse") is not None else result["action"][0].detach().cpu().numpy()
        preds[index] = action
        if n % 40 == 0:
            print(f"[openloop] {n} rgb {rgb_i}", flush=True)
    return preds


def _chain_liftos(preds, ids, p0, R0, qtimes, field):
    from surface.eval.export_openloop import replan_rows
    from surface.backends.hardware.mold_aware_runtime import FixBActionEnsembler, MoldAwareRuntime, fixb_decode_dt, r4_safety_limits

    runtime = MoldAwareRuntime.from_assets(
        "r4_world_fixb_tilt", field_path=FIELD, meta_path=OUT / "fixb_meta.json",
        dry_run=False, limits=r4_safety_limits(0.020, 90.0),
    )
    ens = FixBActionEnsembler(decay_m=0.01)
    feet, dns, times = [], [], []
    k = 0
    for index, gap in replan_rows(ids, EXEC_H):
        if preds[index] is None:
            continue
        if gap:
            ens = FixBActionEnsembler(decay_m=0.01)
            k = 0
        ens.push(k * EXEC_H, preds[index])
        blended = ens.pop(EXEC_H)
        dt = fixb_decode_dt(blended.shape[0], 1, 1.0 / 15.0)
        decoded = runtime.decode_chunk(blended, p0[index], R0[index], dt)
        n = len(decoded["x_s"])
        feet.append(np.asarray(decoded["x_s"]))
        dns.append(np.asarray(decoded["delta_n"]).reshape(-1)[:n])
        times.append(float(qtimes[index]) + np.arange(n) / 15.0)
        k += 1
    return np.concatenate(feet), np.concatenate(dns), np.concatenate(times)


def _chain_r1rel(preds, ids, p0, R0, qtimes, field):
    import PyriteUtility.spatial_math.spatial_utilities as su
    from surface.eval.export_openloop import replan_rows
    from PyriteConfig.tasks.umift.umift_type_conversions import action21_postprocess
    from PyriteUtility.planning_control.temporal_ensemble import blend_pose_chunk, make_pose_ensembler

    ens = make_pose_ensembler(decay_m=0.01)
    xyzs, dns, times = [], [], []
    k = 0
    for index, gap in replan_rows(ids, EXEC_H):
        if preds[index] is None:
            continue
        if gap:
            ens = make_pose_ensembler(decay_m=0.01)
            k = 0
        base = np.eye(4, dtype=np.float64)
        base[:3, :3] = R0[index]
        base[:3, 3] = p0[index]
        command, _vt, stiff, _eoat = action21_postprocess(preds[index], [base], [0])
        pose7 = su.SE3_to_pose7(command[0])
        blended = blend_pose_chunk(
            ens, k * EXEC_H,
            {
                "pose7": pose7,
                "nominal_pose7": pose7,
                "stiffness": np.asarray(stiff[0], dtype=np.float64).reshape(-1),
                "eoat": None,
            },
            EXEC_H,
        )
        xyz = np.asarray(blended["pose7"], dtype=np.float64)[:, :3]
        dn = np.asarray(field.query(xyz)["sd"], dtype=np.float64).reshape(-1)
        xyzs.append(xyz)
        dns.append(dn)
        times.append(float(qtimes[index]) + np.arange(len(xyz)) / 15.0)
        k += 1
    return np.concatenate(xyzs), np.concatenate(dns), np.concatenate(times)


def _run(role, episode, policy, cfg, device, field, zroot) -> dict:
    from omegaconf import OmegaConf

    from surface.policy.drop_depth_inputs import apply_drop_depth_inputs
    from surface.eval.export_openloop import replan_rows
    from surface.labels.fixb_labels import pose7_to_Rp, so3_to_rot6d_rows
    from PyriteConfig.tasks.umift.umift_type_conversions import raw_to_obs_inference
    from PyriteUtility.planning_control.mpc import ModelPredictiveController

    src = _episode(zroot, episode)
    R_tool, position = pose7_to_Rp(src["pose"])
    queried, fn, force = _forces(R_tool, position, src["wrench"], src["wrench_t"], src["robot_t"], field)
    outward = np.asarray(queried["n_out"])
    raw = {
        "rgb_0": src["rgb"],
        "ts_pose_fb_0": src["pose"],
        "robot_time_stamps_0": src["robot_t"],
        "rgb_time_stamps_0": src["rgb_t"],
        "wrench_left_0": src["wrench"],
        "wrench_right_0": np.zeros_like(src["wrench"]),
        "wrench_time_stamps_0": src["wrench_t"],
        "mold_signed_distance_0": np.asarray(queried["sd"], dtype=np.float32).reshape(-1, 1),
        "mold_normal_0": outward.astype(np.float32),
        "mold_R_field_rot6d_0": so3_to_rot6d_rows(np.asarray(queried["R"])).astype(np.float32),
    }
    apply_drop_depth_inputs(cfg)
    shape = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
    packed = {}
    raw_to_obs_inference(raw, packed, shape)
    obs = packed["obs"]
    need = {
        key: (int(attr["horizon"]) - 1) * int(attr["down_sample_steps"]) + 1
        for key, attr in shape["sample"]["obs"]["sparse"].items()
    }
    controller = ModelPredictiveController(
        shape, shape["id_list"], policy, lambda _a: (lambda _t: None), execution_horizon=EXEC_H
    )
    ids = list(range(len(src["rgb_t"])))
    replans = []
    for index, _gap in replan_rows(ids, EXEC_H):
        rgb_i = ids[index]
        robot_i = int(np.searchsorted(src["robot_t"], src["rgb_t"][rgb_i], side="right"))
        wrench_i = int(np.searchsorted(src["wrench_t"], src["rgb_t"][rgb_i], side="right"))
        ends, ok = {}, True
        for key in need:
            if "rgb" in key or "depth" in key:
                ends[key] = rgb_i + 1
            elif "wrench" in key:
                ends[key] = wrench_i
            else:
                ends[key] = robot_i
            ok = ok and ends[key] >= need[key]
        if ok:
            replans.append((index, rgb_i, robot_i, ends))
    print(f"[{role} ep{episode}] {len(replans)} replans", flush=True)
    preds = _predict(controller, obs, need, device, replans, ids)
    p0 = np.zeros((len(ids), 3))
    R0 = np.repeat(np.eye(3)[None], len(ids), axis=0)
    for _index, _rgb_i, robot_i, _ends in replans:
        p0[_index] = position[robot_i - 1]
        R0[_index] = R_tool[robot_i - 1]
    qtimes = src["rgb_t"] - src["rgb_t"][0]
    chain = _chain_liftos if role == "liftos" else _chain_r1rel
    pred_xyz, pred_dn, pred_t = chain(preds, ids, p0, R0, qtimes, field)
    fn_at = np.interp(pred_t, src["robot_t"] - src["rgb_t"][0], fn)
    path = OUT / f"openloop_{role}_ep{episode}.npz"
    np.savez_compressed(
        path, pred_xyz=pred_xyz, pred_dn=pred_dn, pred_t=pred_t, fn_n=fn_at, label=LABEL,
    )
    return _score(
        pred_t, pred_dn, pred_xyz, position, fn_at,
        force, src["wrench_t"] - src["rgb_t"][0],
    )


def main() -> None:
    import json
    import zarr

    from surface.eval.export_openloop import load_policy
    from surface.labels.fixb_labels import pose7_to_Rp
    from surface.field.fixb_smooth_field import SmoothFrameField

    _sign_check()
    _check_score()
    zroot = zarr.open(str(ACP), "r")["data"]
    pose0 = np.asarray(zroot["episode_3"]["ts_pose_fb_0"], dtype=np.float64)
    if not FIELD.exists():
        build_field(pose0[:, :3])
    field = SmoothFrameField(FIELD, FRAMES)
    rows = []
    saved = OUT / "openloop_ep3.npz"
    if saved.exists():
        old = np.load(saved)
        src = _episode(zroot, 3)
        _r, position = pose7_to_Rp(src["pose"])
        rows.append(("liftos", 3, _score(
            old["pred_t"], old["pred_dn"], old["pred_foot"], position, old["fn_n"],
            np.linalg.norm(src["wrench"][:, :3], axis=1), src["wrench_t"] - src["rgb_t"][0],
        )))
        print("[liftos ep3] reused openloop_ep3.npz", flush=True)
    for role, ckpt in CKPT.items():
        policy, cfg, _stock, device = load_policy(ckpt, "cuda")
        for episode in EPISODES:
            if role == "liftos" and episode == 3 and saved.exists():
                continue
            rows.append((role, episode, _run(role, episode, policy, cfg, device, field, zroot)))
        del policy
        import torch
        torch.cuda.empty_cache()
    rows.sort(key=lambda row: (row[1], row[0]))
    (OUT / "openloop_scores.json").write_text(json.dumps(
        {
            "label": LABEL,
            "dn_lt0": "press",
            "dn": "liftos: action δn. r1rel: (tcp-foot)·n_out. both negative into the mold",
            "contact": "|F·n|>=5 N; error |min(|δn|*3000,25) - |F·n||",
            "lift": "|F| falls through 5 N, merged within 0.3 s; hit if δn>0 within ±0.3 s",
            "extent": "longest AABB side, mm. pred path vs demo TCP",
            "rows": [{"ckpt": role, "episode": ep, **score} for role, ep, score in rows],
        },
        indent=2,
    ))
    print("ep  ckpt    err_med  err_p90  hover  lift(n)  pred/demo mm", flush=True)
    for role, episode, score in rows:
        print(
            f"{episode:<3} {role:<7} {score['force_err_median_n']!s:>7} {score['force_err_p90_n']!s:>8} "
            f"{score['hover_frac']!s:>6} {score['lift_recall']!s:>5}({score['n_lifts']}) "
            f"{score['pred_extent_mm']}/{score['demo_extent_mm']}",
            flush=True,
        )


def _plot(vertices, faces, demo, pred, times, dn, fn) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    tri = faces[::5]
    ax.plot_trisurf(
        vertices[:, 0], vertices[:, 1], vertices[:, 2],
        triangles=tri, color="#9aabb6", alpha=0.35, linewidth=0,
    )
    ax.plot(demo[:, 0], demo[:, 1], demo[:, 2], color="#f4d03f", lw=1.5, label="demo foot")
    ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], color="#3498db", lw=1.5, label="predicted foot")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("foot on mesh")
    sec = fig.add_subplot(1, 2, 2)
    sec.plot(times, dn * 1e3, color="#8e44ad", label="predicted δn (mm)")
    other = sec.twinx()
    other.plot(times, fn, color="#e67e22", label="|F·n| (N)")
    sec.set_xlabel("s")
    sec.set_ylabel("δn mm")
    other.set_ylabel("|F·n| N")
    h1, l1 = sec.get_legend_handles_labels()
    h2, l2 = other.get_legend_handles_labels()
    sec.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.suptitle(f"blue_episode_3  {LABEL}")
    fig.tight_layout()
    fig.savefig(OUT / "openloop_ep3.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
