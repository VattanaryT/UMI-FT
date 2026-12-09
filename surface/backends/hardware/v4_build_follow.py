"""Write sealed follow frames for stringer_v4 and the action-position range.

Does not rewrite the source zarr. Reads poses only. The position range is what
the training normalizer sees for reference xyz and virtual-target xyz, over
every RGB query that has a full action horizon.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr

from surface.field.fixb_field import FixBMoldField
from surface.labels.fixb_labels import pose7_to_Rp
from surface.field.v4_field_frames import episode_follow


def _action21(ep) -> np.ndarray:
    from PyriteConfig.tasks.umift.umift_type_conversions import raw_to_action21

    out = {}
    raw_to_action21(ep, out, [0])
    return np.asarray(out["action"], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zarr",
        default="/mnt/data/umidata/ft/datasets/stringer_v4_ffsA_reviewed/acp_replay_buffer.zarr",
    )
    parser.add_argument(
        "--field",
        default="/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz",
    )
    parser.add_argument(
        "--out",
        default="/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/v4_follow_frames.npz",
    )
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    from PyriteUtility.spatial_math import spatial_utilities as su
    from diffusion_policy.common.sampler_umift import sparse_action_indices_from_rgb_timestamps
    from surface.datasets.v4_field_dataset import local_action

    mold = FixBMoldField(args.field)
    root = zarr.open(args.zarr, "r")
    episodes = sorted(root["data"].keys(), key=lambda name: int(name.split("_")[-1]))
    packed = {}
    pos_min = np.full(6, np.inf)
    pos_max = np.full(6, -np.inf)
    n_windows = 0
    for name in episodes:
        ep = root["data"][name]
        pose = np.asarray(ep["ts_pose_fb_0"], dtype=np.float64)
        times = np.asarray(ep["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        rgb = np.asarray(ep["rgb_time_stamps_0"], dtype=np.float64).reshape(-1)
        follow = episode_follow(mold, pose, times, rgb)
        packed[name] = follow.astype(np.float32)
        action = _action21(ep)
        action_times = times[: len(action)]
        rotation, _ = pose7_to_Rp(pose)
        for rgb_id in range(len(rgb)):
            indices, _ = sparse_action_indices_from_rgb_timestamps(
                action_times, rgb, rgb_id, args.horizon, args.stride
            )
            if len(indices) != args.horizon:
                continue
            robot_index = int(np.searchsorted(times, rgb[rgb_id]))
            if robot_index >= len(follow):
                continue
            base = su.pose7_to_SE3(pose[robot_index])
            sample = local_action(action[indices], [0], [base], follow[robot_index])
            block = np.concatenate(
                [sample["sparse"][:, 0:3], sample["sparse"][:, 9:12]], axis=1
            )
            pos_min = np.minimum(pos_min, block.min(axis=0))
            pos_max = np.maximum(pos_max, block.max(axis=0))
            n_windows += 1
            if n_windows == 1:
                stock_rot = sample["sparse"][:, 3:9]
                from PyriteConfig.tasks.umift.umift_type_conversions import action21_to_action_sample

                stock = action21_to_action_sample(action[indices], [], [0], [base])["sparse"]
                if not np.array_equal(stock_rot, stock[:, 3:9]):
                    raise RuntimeError("rotation column changed")
                if not np.array_equal(sample["sparse"][:, 18:21], stock[:, 18:21]):
                    raise RuntimeError("stiffness or gripper column changed")
        print(f"{name} frames={len(follow)} windows_so_far={n_windows}", flush=True)

    out = Path(args.out)
    np.savez_compressed(out, **packed)
    stats = out.with_name("v4_action_pos_range.npz")
    np.savez(
        stats,
        pos_min=pos_min,
        pos_max=pos_max,
        n_windows=np.int64(n_windows),
        horizon=np.int64(args.horizon),
        stride=np.int64(args.stride),
    )
    print(f"wrote {out}")
    print(f"wrote {stats} windows={n_windows}")
    print("ref_xyz_min_mm", (pos_min[:3] * 1000).round(1))
    print("ref_xyz_max_mm", (pos_max[:3] * 1000).round(1))
    print("vt_xyz_min_mm", (pos_min[3:] * 1000).round(1))
    print("vt_xyz_max_mm", (pos_max[3:] * 1000).round(1))


if __name__ == "__main__":
    main()
