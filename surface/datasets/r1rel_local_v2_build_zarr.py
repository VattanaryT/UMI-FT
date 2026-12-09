#!/usr/bin/env python3
"""Hardlink r1rel_world and write mold_R_follow_0 with the v2 sign rule.

New directory only. Refuses if the destination exists. Does not open
r1rel_local for writing. Stiffness stays the hardlinked ACP array.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import zarr

from surface.datasets.fixb_build_datasets import episode_names, link_tree, replace_array
from surface.field.fixb_field import FixBMoldField
from surface.labels.fixb_labels import pose7_to_Rp, so3_to_rot6d_rows
from surface.backends.hardware.r1rel_local import SIGN_MOTION_M, choose_follow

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


def _write_mold(group, field: FixBMoldField) -> None:
    """Closest-point mold obs. Does not touch pose, stiffness, or wrench."""
    if "mold_signed_distance_0" in group:
        return
    _tool, position = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
    obs = field.query(position, with_curvature=True)
    rotation = obs["R"]
    replace_array(group, "mold_x_s_0", obs["x_s"].astype(np.float32))
    replace_array(group, "mold_R_field_0", rotation.reshape(-1, 9).astype(np.float32))
    replace_array(group, "mold_R_field_rot6d_0", so3_to_rot6d_rows(rotation).astype(np.float32))
    replace_array(group, "mold_normal_0", rotation[..., 2].astype(np.float32))
    replace_array(group, "mold_signed_distance_0", obs["sd"].reshape(-1, 1).astype(np.float32))
    replace_array(group, "mold_curvature_0", obs["curv"].astype(np.float32))


def build(src: Path, dst: Path, field_path: Path | None = None) -> None:
    if src.resolve() == dst.resolve() or dst.resolve() == OLD.resolve():
        raise SystemExit(f"refusing to write {dst}")
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    if field_path is not None:
        os.environ["UMIFT_MOLD_FIELD"] = str(field_path)
        import surface.backends.hardware.r1rel_local as r1rel_local

        r1rel_local._field = None
        r1rel_local._smooth_table = None
    mold = FixBMoldField(field_path) if field_path is not None else None
    link_tree(src, dst)
    root = zarr.open(dst, "a")
    steps = 0
    for name in episode_names(root["data"]):
        group = root["data"][name]
        before = np.asarray(group["stiffness_0"])
        tool, position = pose7_to_Rp(np.asarray(group["ts_pose_fb_0"]))
        times = np.asarray(group["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        rgb = np.asarray(group["rgb_time_stamps_0"]) if "rgb_time_stamps_0" in group else None
        if len(tool) != len(times):
            raise SystemExit(f"{name} tool {len(tool)} != times {len(times)}")
        if mold is not None:
            _write_mold(group, mold)
        follow, _frames, _feet, _anchors = choose_follow(position, times, rgb, tool[0], None)
        replace_array(group, "mold_R_follow_0", follow.astype(np.float32))
        if not np.array_equal(np.asarray(group["stiffness_0"]), before):
            raise SystemExit(f"{name} stiffness changed")
        steps += len(follow)
        print(f"[follow] {name} steps={len(follow)}", flush=True)
    root.attrs["r1rel_local_v2"] = {
        "source": str(src),
        "field": str(field_path) if field_path is not None else "",
        "follow": "causal_sign_frames",
        "omega_deg_s": None,
        "sign_motion_m": SIGN_MOTION_M,
        "episode_start": "smooth-field t1, no past motion",
        "sign_anchor": "moves only when |foot - anchor| >= sign_motion_m",
        "stiffness": "hardlinked from source",
    }
    print(f"[wrote] {dst} episodes={len(episode_names(root['data']))} steps={steps} stiffness_match=1")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SRC)
    ap.add_argument("--dest", type=Path, default=DST)
    ap.add_argument("--field", type=Path, default=None)
    args = ap.parse_args()
    build(args.source, args.dest, args.field)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
