#!/usr/bin/env python3
"""Hardlink the odom r1rel zarr and add mold_R_follow_0.

The follow frame is seeded from the measured TCP, flips a nearer 180° tangent,
then slews toward the live field at FOLLOW_OMEGA_DEG_S. Does not rewrite
r1rel_world. The old hold-until-return array is not written.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr

from surface.datasets.fixb_build_datasets import episode_names, link_tree, replace_array
from surface.labels.fixb_labels import pose7_to_Rp
from surface.backends.hardware.r1rel_local import FOLLOW_OMEGA_DEG_S, follow_frames

SRC = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_world/acp_replay_buffer.zarr"
)
DST = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local/acp_replay_buffer.zarr"
)


def build(src: Path, dst: Path, force: bool) -> None:
    if src.resolve() == dst.resolve():
        raise RuntimeError("refusing to build a zarr onto itself")
    if dst.exists() and not force:
        raise RuntimeError(f"{dst} exists; pass --force to replace it")
    link_tree(src, dst)
    root = zarr.open(dst, "a")
    steps = 0
    for name in episode_names(root["data"]):
        group = root["data"][name]
        field = np.asarray(group["mold_R_field_0"], dtype=np.float64).reshape(-1, 3, 3)
        tool, _p = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
        times = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        if not (len(field) == len(tool) == len(times)):
            raise RuntimeError(f"{name} field {len(field)} tool {len(tool)} time {len(times)}")
        follow = follow_frames(field, times, tool[0], FOLLOW_OMEGA_DEG_S)
        replace_array(group, "mold_R_follow_0", follow)
        steps += len(follow)
        print(f"[follow] {name} steps={len(follow)}", flush=True)
    root.attrs["r1rel_local"] = {
        "source": str(src),
        "follow": "r1rel_local.follow_frames",
        "omega_deg_s": FOLLOW_OMEGA_DEG_S,
        "seed": "ts_pose_fb_0 rotation at the first robot sample",
        "position_frame": "mold_R_follow_0 at the query robot index",
        "rotation": "tcp relative, unchanged",
    }
    print(f"[wrote] {dst} episodes={len(episode_names(root['data']))} steps={steps} omega={FOLLOW_OMEGA_DEG_S}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SRC)
    parser.add_argument("--dest", type=Path, default=DST)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build(args.source, args.dest, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
