#!/usr/bin/env python3
"""Open-loop label compare of v2 follow vs r1rel_local on the seed-42 val episodes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diffusion_policy.common.sampler_umift import get_val_mask
from fixb_labels import pose7_to_Rp
from heading_tilt import geodesic_deg
from r1rel_local import SIGN_MOTION_M, _packer_field_frames

OLD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local/acp_replay_buffer.zarr"
)
NEW = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local_v2_anchor/acp_replay_buffer.zarr"
)


def _consecutive_agree(follow, feet) -> tuple[float, int]:
    """t1 against the raw sample-to-sample foot step. No 5 mm gate."""
    delta = np.diff(feet, axis=0)
    step = np.linalg.norm(delta, axis=1)
    use = step > 1e-6
    if not np.any(use):
        return float("nan"), 0
    dots = np.einsum("ij,ij->i", follow[1:, :, 0], delta)
    return float(np.mean(dots[use] >= 0.0)), int(np.sum(use))


def _decision_agree(follow, feet) -> tuple[float, int]:
    """t1 against the anchor displacement, only on samples that move the anchor."""
    anchor = np.array(feet[0], copy=True)
    ok = []
    for i in range(1, len(feet)):
        delta = feet[i] - anchor
        if float(np.linalg.norm(delta)) < SIGN_MOTION_M:
            continue
        ok.append(float(np.dot(follow[i, :, 0], delta)) >= 0.0)
        anchor = np.array(feet[i], copy=True)
    if not ok:
        return float("nan"), 0
    return float(np.mean(ok)), len(ok)


def _t2_std(follow, position, times, rgb) -> float:
    if len(rgb) < 3:
        return float("nan")
    dt = float(np.median(np.diff(rgb)))
    vals = []
    for rgb_id in range(0, len(rgb) - 64, 8):
        now = int(np.searchsorted(times, rgb[rgb_id]))
        if now >= len(position):
            continue
        target_t = rgb[rgb_id] + np.arange(64) * dt
        idx = np.clip(np.searchsorted(times, target_t), 0, len(position) - 1)
        rel = (follow[now].T @ (position[idx] - position[now]).T).T
        vals.append(rel[:, 1])
    if not vals:
        return float("nan")
    return float(np.std(np.concatenate(vals)))


def main() -> int:
    old = zarr.open(OLD, "r")["data"]
    new = zarr.open(NEW, "r")["data"]
    names = sorted(old.keys(), key=lambda name: int(name.split("_")[-1]))
    mask = get_val_mask(len(names), 0.1, seed=42)
    print(f"val episodes {int(mask.sum())} / {len(names)}")
    rows = []
    for name, held in zip(names, mask):
        if not held:
            continue
        a = old[name]
        b = new[name]
        stiff = float(np.max(np.abs(np.asarray(a["stiffness_0"]) - np.asarray(b["stiffness_0"]))))
        _r, position = pose7_to_Rp(np.asarray(a["ts_pose_fb_0"]))
        times = np.asarray(a["robot_time_stamps_0"]).reshape(-1)
        rgb = np.asarray(a["rgb_time_stamps_0"]).reshape(-1)
        _frames, feet = _packer_field_frames(position, times, rgb)
        old_f = np.asarray(a["mold_R_follow_0"], dtype=np.float64)
        new_f = np.asarray(b["mold_R_follow_0"], dtype=np.float64)
        step = geodesic_deg(new_f[:-1], new_f[1:])
        gap = geodesic_deg(old_f, new_f)
        rows.append(
            (
                name,
                stiff,
                float(np.median(gap)),
                float(np.percentile(step, 95)),
                _consecutive_agree(new_f, feet),
                _decision_agree(new_f, feet),
                _consecutive_agree(old_f, feet),
                _decision_agree(old_f, feet),
                _t2_std(new_f, position, times, rgb),
                _t2_std(old_f, position, times, rgb),
            )
        )
        print(
            f"{name} stiff {stiff:.3g}  follow_gap_med {rows[-1][2]:.2f} deg  "
            f"v2_step_p95 {rows[-1][3]:.2f} deg  "
            f"consec v2 {rows[-1][4][0]:.3f} n={rows[-1][4][1]}  "
            f"decision v2 {rows[-1][5][0]:.3f} n={rows[-1][5][1]}  "
            f"consec old {rows[-1][6][0]:.3f}  decision old {rows[-1][7][0]:.3f}  "
            f"t2_std v2 {rows[-1][8]*1e3:.1f} mm old {rows[-1][9]*1e3:.1f} mm",
            flush=True,
        )
    stiff = max(row[1] for row in rows)
    print(f"[summary] val {len(rows)}  max_stiff_abs {stiff:.3g}")
    return 0 if stiff == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
