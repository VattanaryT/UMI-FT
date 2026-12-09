"""Offline check for the v4_smooth launch guard. Does not open the robot.

Ingests blue episode 1 through the causal packer, decodes a zero-translation
horizon-0 action, and prints the ready count and the follow-vs-field angle.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import zarr

os.environ["UMIFT_V4_FIELD"] = "1"
os.environ["UMIFT_V4_FIELD_CAUSAL"] = "1"
os.environ["UMIFT_V4_FIELD_NPZ"] = (
    "/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz"
)
os.environ["UMIFT_WORKCELL_EXTRINSICS"] = (
    "/home/boeing/umi_ft_ws/worktrees/UMI-FT-v4_launch_guard/"
    "surface/configs/extrinsics/layup_workcell_extrinsics_20261116_orange.yaml"
)

from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp
from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
import PyriteConfig.tasks.umift.umift_type_conversions as conversions
from surface.backends.hardware.v4_field_runtime import (
    action21_postprocess_v4,
    assert_decode_matches_field,
    install_postprocess,
    packer_ready,
    reset_online_carry,
    ingest_base_poses,
    set_packer_query_time,
)

ZARR = "/mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr"
EP = "episode_1"


def main() -> None:
    bound = install_postprocess()
    hook = conversions.action21_postprocess is action21_postprocess_v4 is bound
    group = zarr.open(ZARR, mode="r")["data"][EP]
    pose_fix = np.asarray(group["ts_pose_fb_0"], dtype=np.float64)
    robot_t = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
    rgb_t = np.asarray(group["rgb_time_stamps_0"], dtype=np.float64).reshape(-1)
    T_fix_from_base = load_workcell_extrinsics().T_fixture_from_right_base
    T_base_from_fix = np.linalg.inv(T_fix_from_base)
    R_fix, p_fix = pose7_to_Rp(pose_fix)
    R_base = np.einsum("ij,njk->nik", T_base_from_fix[:3, :3], R_fix)
    p_base = (T_base_from_fix[:3, :3] @ p_fix.T).T + T_base_from_fix[:3, 3]
    pose_base = Rp_to_pose7(R_base, p_base)

    action = np.zeros((1, 21), dtype=np.float64)
    action[0, 3:9] = np.array([1, 0, 0, 0, 1, 0])
    action[0, 12:18] = action[0, 3:9]

    def one(now: float):
        reset_online_carry()
        keep = robot_t <= float(now)
        ingest_base_poses(pose_base[keep], robot_t[keep], rgb_t[rgb_t <= float(now)])
        set_packer_query_time(float(now))
        i = int(np.flatnonzero(keep)[-1])
        SE3 = np.eye(4)
        SE3[:3, :3] = R_base[i]
        SE3[:3, 3] = p_base[i]
        action21_postprocess_v4(action, {0: SE3}, [0])
        ang = assert_decode_matches_field(p_base[i], limit_deg=180.0)
        return int(packer_ready()), float(ang), float(now - robot_t[0])

    # First RGB that is 2 s into the episode: the earliest buffer a live
    # cycle can have once the packer has seen a next frame.
    first_now = float(rgb_t[np.searchsorted(rgb_t, robot_t[0] + 2.0)])
    mid_now = float(robot_t[0] + 0.5 * (robot_t[-1] - robot_t[0]))
    first = one(first_now)
    mid = one(mid_now)
    print(f"hook_bound {hook}")
    print(f"extrinsics {load_workcell_extrinsics().path}")
    print(f"field {os.environ['UMIFT_V4_FIELD_NPZ']}")
    print(f"ready_first {first[0]} angle_h0 {first[1]:.2f} deg t {first[2]:.2f} s")
    print(f"ready_mid {mid[0]} angle_h0 {mid[1]:.2f} deg t {mid[2]:.2f} s")
    print(f"guard_would_send_first {first[1] <= 60.0}")
    print(f"guard_would_send_mid {mid[1] <= 60.0}")


if __name__ == "__main__":
    main()
