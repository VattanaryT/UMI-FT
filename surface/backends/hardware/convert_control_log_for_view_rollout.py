#!/usr/bin/env python3
"""Copy today's control logs into the layout view_rollout.py reads.

Originals are not written. Unchanged zarr arrays and camera files are symlinked.
``action/delta_n`` is created in the copy. It is not a logged mold delta_n.
When the log has ``vt_depth_raw_m``, delta_n = -vt_depth_raw_m, the commanded
virtual target's signed distance along the outward normal. Otherwise it is
sd_tcp + (p_vt - p_tcp) · n from the logged virtual target and mold geom.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import zarr

DEST = Path("/mnt/data/umidata/ft/vtevy/rollouts/2026-12-01_converted")
EXTRINSICS = (
    "/home/boeing/umi_ft_ws/worktrees/UMI-FT-r1rel_local/"
    "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml"
)
LOG = Path("/home/boeing/data/control_log")

# label, source. 5845 is the only one marked best.
RUNS = (
    ("11:53 baseline lat off depth off exec 6 HIST off seed off odom_corr 4794",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796154794"),
    ("11:55 baseline lat off depth off exec 6 HIST off seed off odom_corr 4904",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout1_1796154904"),
    ("12:13 field lat off depth off exec 6 HIST off seed off odom_corr 6026",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796156026"),
    ("12:39 field lat 4 mm depth 10 mm exec 6 HIST off seed off odom_corr 7582",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796157582"),
    ("12:55 field lat 4 mm depth 10 mm exec 6 HIST on seed off odom_corr 8557",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796158557"),
    ("12:56 field lat 4 mm depth 10 mm exec 6 HIST on seed off odom_corr 8592",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout1_1796158592"),
    ("12:59 baseline lat 4 mm depth 10 mm exec 6 HIST on seed off odom_corr 8749",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796158749"),
    ("14:32 baseline lat 4 mm depth 20 mm exec 6 HIST on seed off odom_corr 4348",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796164348"),
    ("14:34 baseline lat 4 mm depth 50 mm exec 6 HIST on seed off odom_corr 4488",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796164488"),
    ("14:38 field lat 50 mm depth 10 mm exec 6 HIST on seed off odom_corr 4692",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796164692"),
    ("14:38 field lat 50 mm depth 10 mm exec 6 HIST on seed off odom_corr 4714",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout1_1796164714"),
    ("14:40 baseline lat 4 mm depth 100 mm exec 6 HIST on seed off odom_corr 4852",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796164852"),
    ("14:57 field lat 1 mm depth 100 mm exec 6 HIST on seed off odom_corr 5828",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796165828"),
    ("14:57 best field lat 1 mm depth 100 mm exec 6 HIST on seed off odom_corr 5845",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout1_1796165845"),
    ("15:02 field lat 1 mm depth 100 mm exec 6 HIST on seed off odom_corr 6141",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout2_1796166141"),
    ("15:04 field lat 1 mm depth 100 mm exec 12 HIST on seed off odom_corr 6271",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout0_1796166271"),
    ("15:05 field lat 1 mm depth 100 mm exec 12 HIST on seed off odom_corr 6322",
     LOG / "r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout1_1796166322"),
    ("15:36 field lat step off accum 4 mm depth 10 mm exec 6 HIST on seed off packer fixb 8176",
     LOG / "oct_v35_h4s_r1rel_local_e-1_rollout0_1796168176"),
    ("15:36 field lat step off accum 4 mm depth 10 mm exec 6 HIST on seed off packer fixb 8206",
     LOG / "oct_v35_h4s_r1rel_local_e-1_rollout1_1796168206"),
    ("15:45 field lat step off accum 4 mm depth 100 mm exec 6 HIST on seed off packer fixb 8726",
     LOG / "oct_v35_h4s_r1rel_local_e-1_rollout0_1796168726"),
    ("15:47 field lat step off accum 1 mm depth 100 mm exec 6 HIST on seed off packer fixb 8820",
     LOG / "oct_v35_h4s_r1rel_local_e-1_rollout0_1796168820"),
    ("15:52 field lat 1 mm depth 100 mm exec 6 HIST on seed off odom_corr bestrepro",
     LOG / "r1rel_local_e195_bestrepro_2026-12-01"),
    ("15:54 baseline lat 4 mm depth 100 mm exec 6 HIST on seed off odom_corr 9288",
     LOG / "r1rel_e195_trainmold/checkpoints_e-1_rollout0_1796169288"),
    ("16:05 field lat 1 mm depth 100 mm exec 6 HIST on seed off odom_corr best5845",
     LOG / "r1rel_local_e195_best5845"),
)

DERIVED_FROM_DEPTH = (
    "DERIVED, not logged. delta_n = -vt_depth_raw_m, the commanded virtual "
    "target's signed distance along the outward normal, (vt - foot)·n."
)
DERIVED_FROM_POSE = (
    "DERIVED, not logged. This log has no vt_depth_raw_m. delta_n = "
    "sd_tcp + (p_vt - p_tcp)·n from ts_virtual_targets_0 and robot0_mold_geom."
)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if src.is_dir():
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def _mirror(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in src.iterdir():
        target = dst / child.name
        if child.name.startswith("horizon_") and (child / ".zgroup").is_file():
            _mirror_horizon(child, target)
        else:
            _link_or_copy(child, target)


def _mirror_horizon(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in src.iterdir():
        target = dst / child.name
        if child.name == "action" and (child / ".zgroup").is_file():
            _mirror_action(child, target)
        else:
            _link_or_copy(child, target)


def _mirror_action(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for child in src.iterdir():
        if child.name == "delta_n":
            continue
        _link_or_copy(child, dst / child.name)


def _robot_pose(folder: str, stamp: float):
    import json
    import re

    path = Path(folder) / "robot_data_0.json"
    if not path.is_file():
        return None
    text = re.sub(r",(\s*[}\]])", r"\1", path.read_text())
    rows = json.loads(text)
    times = np.array([row["robot_time_stamps"] for row in rows], dtype=np.float64)
    if len(times) > 2 and float(np.median(np.diff(times))) > 0.2:
        times = times / 1000.0
    pose = np.array([row["ts_pose_fb"] for row in rows], dtype=np.float64)
    index = int(np.clip(np.searchsorted(times, stamp), 0, len(times) - 1))
    if index > 0 and abs(times[index - 1] - stamp) < abs(times[index] - stamp):
        index -= 1
    return pose[index]


def _delta_n(action, geom, T, robot_folder: str) -> tuple[np.ndarray, str]:
    if "vt_depth_raw_m" in action:
        depth = np.asarray(action["vt_depth_raw_m"], dtype=np.float64).reshape(-1)
        return -depth, DERIVED_FROM_DEPTH
    from surface.labels.fixb_labels import pose7_to_Rp

    virtual = np.asarray(action["ts_virtual_targets_0"], dtype=np.float64)
    _, vt = pose7_to_Rp(virtual)
    vt_fix = vt @ T[:3, :3].T + T[:3, 3]
    normal = np.asarray(geom[-1, 1:4], dtype=np.float64)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
    sd = float(geom[-1, 0])
    stamp = float(np.asarray(action["timestamps_s"]).reshape(-1)[0])
    tcp = _robot_pose(robot_folder, stamp)
    if tcp is None:
        nominal = np.asarray(action["ts_nominal_targets_0"], dtype=np.float64)
        _, nom = pose7_to_Rp(nominal)
        nom_fix = nom @ T[:3, :3].T + T[:3, 3]
        values = np.sum((vt_fix - nom_fix) * normal, axis=1)
        note = (
            "DERIVED, not logged. No vt_depth_raw_m and no robot json. "
            "delta_n = (p_vt - p_nominal)·n."
        )
        return values, note
    _, tcp_p = pose7_to_Rp(tcp.reshape(1, 7))
    tcp_fix = tcp_p @ T[:3, :3].T + T[:3, 3]
    values = sd + np.sum((vt_fix - tcp_fix) * normal, axis=1)
    return values, DERIVED_FROM_POSE


def convert_one(label: str, src: Path, T: np.ndarray) -> None:
    if not (src / "horizon_0").is_dir():
        raise FileNotFoundError(src)
    dst = DEST / label
    if dst.exists():
        raise FileExistsError(dst)
    _mirror(src, dst)
    source = zarr.open_group(str(src), mode="r")
    group = zarr.open_group(str(dst), mode="a")
    group.attrs["viewer_label"] = label
    group.attrs["converted_from"] = str(src)
    group.attrs["delta_n_derived"] = True
    notes = set()
    for name in source.keys():
        if not str(name).startswith("horizon_"):
            continue
        action_src = source[name]["action"]
        geom = np.asarray(source[name]["obs_policy"]["robot0_mold_geom"])
        values, note = _delta_n(
            action_src, geom, T, str(source.attrs.get("episode_data_folder", ""))
        )
        array = group[name]["action"].create_dataset(
            "delta_n", data=np.asarray(values, dtype=np.float64), overwrite=True
        )
        array.attrs["derived"] = True
        array.attrs["derived_from"] = note
        notes.add(note)
    group.attrs["delta_n_derived_from"] = " | ".join(sorted(notes))
    print(f"wrote {label}  delta_n0={float(values[0]):.4f} m", flush=True)


NORM_PKL = (
    Path(__file__).resolve().parents[2]
    / "datasets" / "assets"
    / "normalizers"
    / "oct_v35_h4s_r1rel_local_action_pose_normalizer_5dc6c3000974.pkl"
)
POSE_DT_S = 0.16
_NORM = None
_FIELD = None


def _normalizer():
    global _NORM
    if _NORM is None:
        import pickle

        saved = pickle.load(NORM_PKL.open("rb"))
        params = saved.params_dict["action"]
        scale = params["scale"].detach().float().cpu().numpy().reshape(-1)
        offset = params["offset"].detach().float().cpu().numpy().reshape(-1)
        _NORM = (scale.astype(np.float64), offset.astype(np.float64))
    return _NORM


def _field():
    global _FIELD
    if _FIELD is None:
        from surface.field.fixb_field import FixBMoldField

        _FIELD = FixBMoldField(
            Path(
                "/mnt/data/umidata/ft/mold_aware_datasets/"
                "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz"
            )
        )
    return _FIELD


def _robot_stream(folder: str):
    import json
    import re

    path = Path(folder) / "robot_data_0.json"
    if not path.is_file():
        return None
    text = re.sub(r",(\s*[}\]])", r"\1", path.read_text())
    rows = json.loads(text)
    times = np.array([row["robot_time_stamps"] for row in rows], dtype=np.float64)
    if len(times) > 2 and float(np.median(np.diff(times))) > 0.2:
        times = times / 1000.0
    pose = np.array([row["ts_pose_fb"] for row in rows], dtype=np.float64)
    wrench = np.array(
        [row.get("robot_wrench") or [0, 0, 0, 0, 0, 0] for row in rows],
        dtype=np.float64,
    )
    return times, pose, wrench


def _nearest(times: np.ndarray, stamp: float) -> int:
    index = int(np.clip(np.searchsorted(times, stamp), 1, len(times) - 1))
    if abs(times[index - 1] - stamp) < abs(times[index] - stamp):
        index -= 1
    return index


def _to_fixture(points, T):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ T[:3, :3].T + T[:3, 3]


def stage_horizon(group, name: str, T: np.ndarray) -> dict | None:
    """One horizon, stages a–g. Positions of d/f/g are fixture-frame.

    a is the training normalizer applied to the logged unnormalized action
    (normalized = raw * scale + offset). b and c are that action's virtual
    target in the follow frame the policy was trained in. d is p_TCP + R @ a
    for both the TCP rotation and the reconstructed follow. e is the logged
    pre-clamp and post-clamp signed distance. f is the target that was sent.
    g is the measured TCP motion and the wrist wrench along the field normal.
    """
    action = group[name]["action"]
    if "raw_action21" not in action or "obs_policy" not in group[name]:
        return None
    from PyriteUtility.spatial_math import spatial_utilities as su
    from surface.backends.hardware.r1rel_local import FOLLOW_OMEGA_DEG_S, follow_frames
    from surface.field.rot6d import rot6d_rows_to_R

    raw = np.asarray(action["raw_action21"], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 12:
        return None
    scale, offset = _normalizer()
    width = min(raw.shape[1], scale.shape[0])
    normalized = raw[:, :width] * scale[:width] + offset[:width]
    obs = group[name]["obs_policy"]
    pose7 = np.asarray(group[name]["obs_inference"]["ts_pose_fb_0"], dtype=np.float64).reshape(7)
    pose9 = np.concatenate(
        [np.asarray(obs["robot0_eef_pos"]), np.asarray(obs["robot0_eef_rot_axis_angle"])],
        axis=-1,
    )
    absolute = su.pose7_to_SE3(pose7) @ su.pose9_to_SE3(pose9.astype(np.float64))
    geom = np.asarray(obs["robot0_mold_geom"], dtype=np.float64)
    field = rot6d_rows_to_R(geom[:, 4:10])
    times = np.arange(len(absolute), dtype=np.float64) * POSE_DT_S
    followed = follow_frames(field, times, absolute[0, :3, :3], FOLLOW_OMEGA_DEG_S)
    R_follow = followed[-1]
    R_tcp = absolute[-1, :3, :3]
    p_tcp = absolute[-1, :3, 3]
    n_geom = geom[-1, 1:4]
    n_geom = n_geom / max(float(np.linalg.norm(n_geom)), 1e-9)
    n_base = T[:3, :3].T @ n_geom
    n_base = n_base / max(float(np.linalg.norm(n_base)), 1e-9)
    t1 = T[:3, :3].T @ field[-1, :, 0]
    t2 = T[:3, :3].T @ field[-1, :, 1]
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-9)
    t2 = t2 / max(float(np.linalg.norm(t2)), 1e-9)

    vt_local = raw[:, 9:12]
    d_follow = p_tcp + (R_follow @ vt_local.T).T
    d_tcp = p_tcp + (R_tcp @ vt_local.T).T
    stamps = np.asarray(action["timestamps_s"], dtype=np.float64).reshape(-1)
    exe = int(len(stamps))
    sent = np.asarray(action["ts_virtual_targets_0"], dtype=np.float64)[:, :3]
    err_follow = np.linalg.norm(d_follow[:exe] - sent, axis=1)
    err_tcp = np.linalg.norm(d_tcp[:exe] - sent, axis=1)
    follow_mm = float(err_follow.mean()) * 1e3
    tcp_mm = float(err_tcp.mean()) * 1e3
    if min(follow_mm, tcp_mm) > 5.0:
        match = "neither"
    elif tcp_mm < follow_mm:
        match = "tcp"
    else:
        match = "follow"
    R_used = R_tcp if match == "tcp" else R_follow

    def along(points):
        delta = np.asarray(points, dtype=np.float64).reshape(-1, 3) - p_tcp
        return (
            delta @ t1 * 1e3,
            delta @ t2 * 1e3,
            delta @ n_base * 1e3,
        )

    d_f_t1, d_f_t2, d_f_n = along(d_follow)
    d_t_t1, d_t_t2, d_t_n = along(d_tcp)
    f_t1, f_t2, f_n = along(sent)
    raw_sd = clamp_sd = fired = None
    if "vt_depth_raw_m" in action:
        raw_sd = -np.asarray(action["vt_depth_raw_m"], dtype=np.float64).reshape(-1) * 1e3
        clamp_sd = -np.asarray(action["vt_depth_clamped_m"], dtype=np.float64).reshape(-1) * 1e3
        fired = np.asarray(action["vt_clamp_fired"]).reshape(-1).astype(int)
    nominal = np.asarray(action["ts_nominal_targets_0"], dtype=np.float64)[:, :3]
    nominal_fix = _to_fixture(nominal[:1], T)[0]
    query = _field().query(nominal_fix)
    n_clamp = np.asarray(query["R"], dtype=np.float64).reshape(3, 3)[:, 2]
    n_decode_fix = T[:3, :3] @ R_used[:, 2]
    n_decode_fix = n_decode_fix / max(float(np.linalg.norm(n_decode_fix)), 1e-9)
    n_clamp = n_clamp / max(float(np.linalg.norm(n_clamp)), 1e-9)
    dot = float(np.clip(np.dot(n_decode_fix, n_clamp), -1.0, 1.0))
    robot = _robot_stream(str(group.attrs.get("episode_data_folder", "")))
    g_dn = None
    g_wrench = None
    g_path = None
    if robot is not None:
        r_t, r_pose, r_w = robot
        i0 = _nearest(r_t, float(stamps[0]))
        i1 = _nearest(r_t, float(stamps[-1]))
        p0 = _to_fixture(r_pose[i0, :3], T)[0]
        p1 = _to_fixture(r_pose[i1, :3], T)[0]
        g_dn = float(np.dot(p1 - p0, n_geom)) * 1e3
        take = (r_t >= float(stamps[0]) - 0.02) & (r_t <= float(stamps[-1]) + 0.05)
        if np.any(take):
            g_path = _to_fixture(r_pose[take, :3][::8], T)
        force_base = R_tcp @ r_w[i0, :3]
        g_wrench = float(np.dot(force_base, n_base))
    return {
        "a_n": normalized[:, 11],
        "b_t1": vt_local[:, 0] * 1e3,
        "b_t2": vt_local[:, 1] * 1e3,
        "b_n": vt_local[:, 2] * 1e3,
        "d_follow_t1": d_f_t1,
        "d_follow_t2": d_f_t2,
        "d_follow_n": d_f_n,
        "d_tcp_t1": d_t_t1,
        "d_tcp_t2": d_t_t2,
        "d_tcp_n": d_t_n,
        "f_t1": f_t1,
        "f_t2": f_t2,
        "f_n": f_n,
        "raw_sd": raw_sd,
        "clamp_sd": clamp_sd,
        "fired": fired,
        "exe": exe,
        "match": match,
        "err_follow_mm": follow_mm,
        "err_tcp_mm": tcp_mm,
        "decode_n_dot_clamp_n": dot,
        "decode_vs_clamp_deg": float(np.degrees(np.arccos(dot))),
        "g_tcp_dn_mm": g_dn,
        "g_wrench_n": g_wrench,
        "d_follow_xyz": _to_fixture(d_follow, T),
        "d_tcp_xyz": _to_fixture(d_tcp, T),
        "f_xyz": _to_fixture(sent, T),
        "g_path": g_path,
        "normalizer": NORM_PKL.name,
    }


def _store_vector(parent, key: str, values) -> None:
    if values is None:
        return
    array = parent.create_dataset(key, data=np.asarray(values), overwrite=True)
    array.attrs["derived"] = True


def fill_stages(dst: Path, T: np.ndarray) -> None:
    group = zarr.open_group(str(dst), mode="a")
    summary = []
    names = sorted(
        (key for key in group.keys() if str(key).startswith("horizon_")),
        key=lambda key: int(str(key).split("_")[1]),
    )
    for name in names:
        packed = stage_horizon(group, name, T)
        if packed is None:
            continue
        parent = group[name].require_group("stages")
        for key in (
            "a_n", "b_t1", "b_t2", "b_n",
            "d_follow_t1", "d_follow_t2", "d_follow_n",
            "d_tcp_t1", "d_tcp_t2", "d_tcp_n",
            "f_t1", "f_t2", "f_n",
            "raw_sd", "clamp_sd", "fired",
            "d_follow_xyz", "d_tcp_xyz", "f_xyz", "g_path",
        ):
            _store_vector(parent, key, packed[key])
        parent.attrs["derived"] = True
        parent.attrs["match"] = packed["match"]
        parent.attrs["err_follow_mm"] = packed["err_follow_mm"]
        parent.attrs["err_tcp_mm"] = packed["err_tcp_mm"]
        parent.attrs["decode_n_dot_clamp_n"] = packed["decode_n_dot_clamp_n"]
        parent.attrs["decode_vs_clamp_deg"] = packed["decode_vs_clamp_deg"]
        if packed["g_tcp_dn_mm"] is not None:
            parent.attrs["g_tcp_dn_mm"] = float(packed["g_tcp_dn_mm"])
        if packed["g_wrench_n"] is not None:
            parent.attrs["g_wrench_n"] = float(packed["g_wrench_n"])
        parent.attrs["exe"] = int(packed["exe"])
        parent.attrs["normalizer"] = packed["normalizer"]
        parent.attrs["derived_from"] = (
            "DERIVED. a = logged raw_action21 through the r1rel-local normalizer. "
            "b/c = virtual-target columns 9:12, the follow frame the policy trains in. "
            "d_follow = p_TCP + R_follow @ a, R_follow rebuilt at 180 deg/s from the "
            "logged 8 s pose window. d_tcp = p_TCP + R_TCP @ a. "
            "e raw_sd/clamp_sd = -vt_depth_*_m. f = ts_virtual_targets_0. "
            "g = measured TCP motion and wrist wrench along the field normal. "
            "match is whichever decode is closer to f."
        )
        summary.append(packed)
    group.attrs["stages_derived"] = True
    _print_climb(dst.name, summary)
    print(f"stages {dst.name} horizons {len(summary)}", flush=True)


def _print_climb(label: str, rows: list) -> None:
    if not rows:
        return
    first = None
    for index, row in enumerate(rows):
        pred = float(np.max(row["b_n"][: row["exe"]]))
        sent = float(np.max(row["f_n"]))
        if sent > 5.0 and pred < 5.0:
            first = (index, pred, sent, row)
            break
    if first is None:
        return
    index, pred, sent, row = first
    print(
        f"  climb {label}: horizon {index} stage f (sent) "
        f"{sent:.1f} mm outward, executed prediction {pred:.1f} mm, "
        f"decode {row['match']} err follow {row['err_follow_mm']:.2f} "
        f"tcp {row['err_tcp_mm']:.2f} mm, "
        f"decode n vs clamp n {row['decode_vs_clamp_deg']:.1f} deg",
        flush=True,
    )


def _as_list(values, digits=3):
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2:
        return np.round(array, digits).tolist()
    return np.round(array.reshape(-1), digits).tolist()


def stage_json(path: Path, horizon: int, T: np.ndarray) -> dict:
    """Read stored stages, or derive them without writing."""
    group = zarr.open_group(str(path), mode="r")
    name = f"horizon_{horizon}"
    stored = group[name]["stages"] if "stages" in group[name] else None
    if stored is not None and "b_n" in stored:
        attrs = dict(stored.attrs)
        return {
            "h": int(horizon),
            "exe": int(attrs.get("exe", 0)),
            "match": attrs.get("match"),
            "err_follow_mm": attrs.get("err_follow_mm"),
            "err_tcp_mm": attrs.get("err_tcp_mm"),
            "decode_vs_clamp_deg": attrs.get("decode_vs_clamp_deg"),
            "decode_n_dot_clamp_n": attrs.get("decode_n_dot_clamp_n"),
            "g_tcp_dn_mm": attrs.get("g_tcp_dn_mm"),
            "g_wrench_n": attrs.get("g_wrench_n"),
            "note": attrs.get("derived_from", ""),
            "a_n": _as_list(stored["a_n"], 4),
            "b_t1": _as_list(stored["b_t1"]),
            "b_t2": _as_list(stored["b_t2"]),
            "b_n": _as_list(stored["b_n"]),
            "d_follow_n": _as_list(stored["d_follow_n"]),
            "d_tcp_n": _as_list(stored["d_tcp_n"]),
            "d_follow_t1": _as_list(stored["d_follow_t1"]),
            "d_tcp_t1": _as_list(stored["d_tcp_t1"]),
            "f_n": _as_list(stored["f_n"]),
            "f_t1": _as_list(stored["f_t1"]),
            "f_t2": _as_list(stored["f_t2"]),
            "raw_sd": _as_list(stored["raw_sd"]) if "raw_sd" in stored else None,
            "clamp_sd": _as_list(stored["clamp_sd"]) if "clamp_sd" in stored else None,
            "fired": _as_list(stored["fired"], 0) if "fired" in stored else None,
            "d_follow_xyz": _as_list(stored["d_follow_xyz"], 4),
            "d_tcp_xyz": _as_list(stored["d_tcp_xyz"], 4),
            "f_xyz": _as_list(stored["f_xyz"], 4),
            "g_path": _as_list(stored["g_path"], 4) if "g_path" in stored else None,
        }
    packed = stage_horizon(group, name, T)
    if packed is None:
        raise KeyError(name)
    return stage_json_from_packed(horizon, packed)


def stage_json_from_packed(horizon: int, packed: dict) -> dict:
    out = {"h": int(horizon)}
    for key, digits in (
        ("a_n", 4), ("b_t1", 3), ("b_t2", 3), ("b_n", 3),
        ("d_follow_n", 3), ("d_tcp_n", 3), ("d_follow_t1", 3), ("d_tcp_t1", 3),
        ("f_n", 3), ("f_t1", 3), ("f_t2", 3),
        ("raw_sd", 3), ("clamp_sd", 3),
        ("d_follow_xyz", 4), ("d_tcp_xyz", 4), ("f_xyz", 4), ("g_path", 4),
    ):
        out[key] = _as_list(packed.get(key), digits)
    out["fired"] = None if packed.get("fired") is None else [int(v) for v in packed["fired"]]
    for key in (
        "exe", "match", "err_follow_mm", "err_tcp_mm",
        "decode_vs_clamp_deg", "decode_n_dot_clamp_n",
        "g_tcp_dn_mm", "g_wrench_n",
    ):
        out[key] = packed.get(key)
    out["note"] = "derived on read; converter has not stored this horizon yet"
    return out


def main() -> None:
    os.environ["UMIFT_WORKCELL_EXTRINSICS"] = EXTRINSICS
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

    T = np.asarray(load_workcell_extrinsics().T_fixture_from_right_base)
    DEST.mkdir(parents=True, exist_ok=True)
    for label, src in RUNS:
        dst = DEST / label
        if not dst.exists():
            convert_one(label, src, T)
        fill_stages(dst, T)
    print(f"{len(RUNS)} rollouts in {DEST}", flush=True)


if __name__ == "__main__":
    main()
