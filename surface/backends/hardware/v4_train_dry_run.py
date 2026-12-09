"""Offline check for v4_smooth on a training-set val episode. Does not open the robot.

Uses the v4 field the checkpoint was trained with, the October training extrinsics,
and the causal packer. Decodes a zero-translation action and prints the hook
and the follow-vs-field angle.
"""

from __future__ import annotations

import os

import numpy as np
import zarr

os.environ["UMIFT_V4_FIELD"] = "1"
os.environ["UMIFT_V4_FIELD_CAUSAL"] = "1"
os.environ["UMIFT_V4_FIELD_NPZ"] = (
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
os.environ["UMIFT_WORKCELL_EXTRINSICS"] = (
    "/home/boeing/umi_ft_ws/worktrees/UMI-FT-v4_launch_guard/"
    "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml"
)

from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp
from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
import PyriteConfig.tasks.umift.umift_type_conversions as conversions
from diffusion_policy.common.sampler_umift import get_val_mask
from surface.backends.hardware.v4_field_runtime import (
    action21_postprocess_v4,
    assert_decode_matches_field,
    install_postprocess,
    packer_ready,
    reset_online_carry,
    ingest_base_poses,
    set_packer_query_time,
)

ZARR = "/mnt/data/umidata/ft/datasets/stringer_v4_ffsA_reviewed/acp_replay_buffer.zarr"


def main() -> None:
    bound = install_postprocess()
    hook = conversions.action21_postprocess is action21_postprocess_v4 is bound
    n_eps = len(
        [k for k in zarr.open(ZARR, mode="r")["data"].keys() if str(k).startswith("episode_")]
    )
    val = np.flatnonzero(get_val_mask(n_eps, 0.1, seed=42))
    ep = f"episode_{int(val[0])}"
    group = zarr.open(ZARR, mode="r")["data"][ep]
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

    first_now = float(rgb_t[np.searchsorted(rgb_t, robot_t[0] + 2.0)])
    mid_now = float(robot_t[0] + 0.5 * (robot_t[-1] - robot_t[0]))
    first = one(first_now)
    mid = one(mid_now)
    print(f"hook_bound {hook}")
    print(f"episode {ep} val {val.tolist()}")
    print(f"extrinsics {load_workcell_extrinsics().path}")
    print(f"field {os.environ['UMIFT_V4_FIELD_NPZ']}")
    print(f"ready_first {first[0]} angle_h0 {first[1]:.2f} deg at t {first[2]:.2f} s")
    print(f"ready_mid {mid[0]} angle_h0 {mid[1]:.2f} deg at t {mid[2]:.2f} s")


if __name__ == "__main__":
    main()
