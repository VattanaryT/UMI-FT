#!/usr/bin/env python3
"""Hardlink r1rel_world and write mold_R_follow_0 with the v2 sign rule.

New directory only. Refuses if the destination exists. Does not open
r1rel_local for writing. Stiffness stays the hardlinked ACP array.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr

from fixb_build_datasets import episode_names, link_tree, replace_array
from fixb_labels import pose7_to_Rp
from r1rel_local import SIGN_MOTION_M, choose_follow

SRC = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_world/acp_replay_buffer.zarr"
)
DST = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local_v2_anchor/acp_replay_buffer.zarr"
)
OLD = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local/acp_replay_buffer.zarr"
)


def build(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve() or dst.resolve() == OLD.resolve():
        raise SystemExit(f"refusing to write {dst}")
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    link_tree(src, dst)
    root = zarr.open(dst, "a")
    steps = 0
    for name in episode_names(root["data"]):
        group = root["data"][name]
        tool, position = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
        times = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        rgb = np.asarray(group["rgb_time_stamps_0"]) if "rgb_time_stamps_0" in group else None
        if len(tool) != len(times):
            raise SystemExit(f"{name} tool {len(tool)} != times {len(times)}")
        follow, _frames, _feet, _anchors = choose_follow(position, times, rgb, tool[0], None)
        replace_array(group, "mold_R_follow_0", follow.astype(np.float32))
        steps += len(follow)
        print(f"[follow] {name} steps={len(follow)}", flush=True)
    root.attrs["r1rel_local_v2"] = {
        "source": str(src),
        "follow": "causal_sign_frames",
        "omega_deg_s": None,
        "sign_motion_m": SIGN_MOTION_M,
        "episode_start": "smooth-field t1, no past motion",
        "sign_anchor": "moves only when |foot - anchor| >= sign_motion_m",
        "stiffness": "hardlinked from source",
    }
    old = zarr.open(OLD, "r")
    same = np.array_equal(
        np.asarray(root["data"]["episode_0"]["stiffness_0"]),
        np.asarray(old["data"]["episode_0"]["stiffness_0"]),
    )
    if not same:
        raise SystemExit("episode_0 stiffness_0 does not match r1rel_local")
    print(f"[wrote] {dst} episodes={len(episode_names(root['data']))} steps={steps} stiffness_match=1")


def main() -> int:
    build(SRC, DST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
