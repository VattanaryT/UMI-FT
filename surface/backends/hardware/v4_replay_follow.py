#!/usr/bin/env python3
"""Replay two v4 episodes through the runner decode and compare to the sealed follow."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/boeing/umi_ft_ws/worktrees/UMI-FT-v4_field")
sys.path[:0] = [
    str(ROOT / "surface"),
    str(ROOT / "PyriteEnvSuites"),
    str(ROOT / "PyriteML"),
    str(ROOT),
]
os.environ.setdefault("PYRITE_CHECKPOINT_FOLDERS", "/mnt/data/umidata/ft/training_outputs")
os.environ.setdefault(
    "PYRITE_HARDWARE_CONFIG_FOLDERS",
    "/home/boeing/umi_ft_ws/hardware_interfaces/workcell/table_top_manip/config",
)
os.environ.setdefault("PYRITE_CONTROL_LOG_FOLDERS", str(Path.home() / "data/control_log"))
os.environ["UMIFT_V4_FIELD"] = "1"
os.environ["UMIFT_V4_FIELD_NPZ"] = (
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
# Hardcoded orange extrinsics (2026-11-16). This is not the launch mold.
# The v2 launch stays on the October yaml until the mold placement is confirmed.
os.environ["UMIFT_WORKCELL_EXTRINSICS"] = str(
    ROOT / "surface/configs/extrinsics/layup_workcell_extrinsics_20261116_orange.yaml"
)

import zarr
from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp
from surface.field.heading_tilt import geodesic_deg
from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
from PyriteEnvSuites.env_runners.umift_env_runner import (
    pose7_batch_to_fixture,
    se3_batch_fixture_to_base,
)
from surface.backends.hardware.v4_field_runtime import (
    action21_postprocess_v4,
    ingest_base_poses,
    reset_online_carry,
    seal_packer,
    set_packer_query_time,
)
from surface.datasets.v4_field_dataset import local_action
import PyriteUtility.spatial_math.spatial_utilities as su

ZARR = "/mnt/data/umidata/ft/datasets/stringer_v4_ffsA_reviewed/acp_replay_buffer.zarr"
FOLLOW = "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/v4_follow_frames.npz"
EPISODES = (0, 1)


def _se3(R, p):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _future_index(robot_t, rgb_t):
    j_next = np.searchsorted(rgb_t, robot_t, side="right")
    j_next = np.minimum(j_next, len(rgb_t) - 1)
    t_next = rgb_t[j_next]
    return np.clip(np.searchsorted(robot_t, t_next), 0, len(robot_t) - 1)


def _pack(values):
    arr = np.asarray(values, dtype=np.float64)
    p50, p99 = np.percentile(arr, [50, 99])
    return {"median": float(p50), "p99": float(p99), "max": float(arr.max())}


def replay(episode: int, T, stored) -> dict:
    group = zarr.open(ZARR, "r")["data"][f"episode_{episode}"]
    R_tool, p = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
    R_cmd, p_cmd = pose7_to_Rp(np.asarray(group["ts_pose_command_0"]))
    R_vt, p_vt = pose7_to_Rp(np.asarray(group["ts_pose_virtual_target_0"]))
    follow = np.asarray(stored[f"episode_{episode}"], dtype=np.float64)
    robot_t = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
    rgb_t = np.asarray(group["rgb_time_stamps_0"], dtype=np.float64).reshape(-1)
    future = _future_index(robot_t, rgb_t)
    reset_online_carry()
    R_b, p_b = se3_batch_fixture_to_base(R_tool, p, T)
    ingest_base_poses(Rp_to_pose7(R_b, p_b), robot_t, rgb_t)
    seal_packer()
    n = min(len(robot_t), len(follow), len(p_cmd), len(p_vt))
    rot_follow = np.empty(n, dtype=np.float64)
    pos_cmd, pos_vt = [], []
    for i in range(n):
        Rb, pb = se3_batch_fixture_to_base(R_tool[i : i + 1], p[i : i + 1], T)
        SE3_base = _se3(Rb[0], pb[0])
        SE3_fix = _se3(R_tool[i], p[i])
        j = int(future[i])
        absolute = np.zeros((4, 21), dtype=np.float64)
        mats_cmd = np.stack(
            [
                _se3(R_cmd[j], p_cmd[j]),
                _se3(R_tool[i], p[i] + follow[i][:, 0]),
                _se3(R_tool[i], p[i] + follow[i][:, 1]),
                _se3(R_tool[i], p[i] + follow[i][:, 2]),
            ]
        )
        mats_vt = np.stack(
            [
                _se3(R_vt[j], p_vt[j]),
                _se3(R_tool[i], p[i] + follow[i][:, 0]),
                _se3(R_tool[i], p[i] + follow[i][:, 1]),
                _se3(R_tool[i], p[i] + follow[i][:, 2]),
            ]
        )
        absolute[:, 0:9] = su.SE3_to_pose9(mats_cmd)
        absolute[:, 9:18] = su.SE3_to_pose9(mats_vt)
        relative = local_action(absolute, [0], [SE3_fix], follow[i])["sparse"]
        set_packer_query_time(float(robot_t[i]))
        command, virtual, _stiff, _eoat = action21_postprocess_v4(relative, [SE3_base], [0])
        pose_cmd = pose7_batch_to_fixture(Rp_to_pose7(command[0][:, :3, :3], command[0][:, :3, 3]), T)
        pose_vt = pose7_batch_to_fixture(Rp_to_pose7(virtual[0][:, :3, :3], virtual[0][:, :3, 3]), T)
        _R_out, p_out = pose7_to_Rp(pose_cmd)
        recovered = (p_out[1:4] - p[i]).T
        rot_follow[i] = float(geodesic_deg(recovered[None], follow[i][None])[0])
        if j < len(p_cmd):
            pos_cmd.append(float(np.linalg.norm(p_out[0] - p_cmd[j])) * 1e3)
            Rv, pv = pose7_to_Rp(pose_vt)
            pos_vt.append(float(np.linalg.norm(pv[0] - p_vt[j])) * 1e3)
    out = {"follow_deg": _pack(rot_follow), "cmd_mm": _pack(pos_cmd), "vt_mm": _pack(pos_vt)}
    print(
        f"ep {episode} follow med/p99/max "
        f"{out['follow_deg']['median']:.4f}/{out['follow_deg']['p99']:.4f}/{out['follow_deg']['max']:.4f} deg  "
        f"cmd {out['cmd_mm']['median']:.4f}/{out['cmd_mm']['p99']:.4f}/{out['cmd_mm']['max']:.4f} mm  "
        f"vt {out['vt_mm']['median']:.4f}/{out['vt_mm']['p99']:.4f}/{out['vt_mm']['max']:.4f} mm",
        flush=True,
    )
    return out


def main() -> None:
    T = load_workcell_extrinsics().T_fixture_from_right_base
    stored = np.load(FOLLOW)
    results = [replay(episode, T, stored) for episode in EPISODES]
    follow_max = max(row["follow_deg"]["max"] for row in results)
    pos_max = max(max(row["cmd_mm"]["max"], row["vt_mm"]["max"]) for row in results)
    ok = follow_max < 1.0 and pos_max < 1.0
    print(f"follow max {follow_max:.4f} deg  pos max {pos_max:.4f} mm  pass={ok}")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
