#!/usr/bin/env python3
"""Per-demo time with ||F|| inside the stiffness band. Read-only on the zarr.

The paper names are f_min / f_max. The label code stores them as f_low / f_high
in postprocessing_add_virtual_target_label_umift.py (2 N and 8 N). Force is the
3-vector of the 1 s moving average, the same signal VirtualTargetEstimator sees.
The 5 s start pad is not demo time and is left out.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import zarr

from PyriteUtility.data_pipeline.wrench_baseline_utils import time_based_moving_average

ZARR = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_world/acp_replay_buffer.zarr"
)
OUT = Path(__file__).resolve().parent / "force_band" / "time_in_force_band.csv"
F_MIN_N = 2.0
F_MAX_N = 8.0
SMOOTH_S = 1.0


def in_band_seconds(force: np.ndarray, time_s: np.ndarray) -> tuple[float, float]:
    dt = np.diff(time_s)
    keep = dt > 0.0
    inside = (force[:-1] >= F_MIN_N) & (force[:-1] <= F_MAX_N) & keep
    return float(dt[inside].sum()), float(dt[keep].sum())


def main() -> None:
    root = zarr.open(ZARR, "r")
    pad_s = float(root.attrs["start_pad_seconds"])
    rows = []
    for name in sorted(root["data"].keys(), key=lambda s: int(s.split("_")[-1])):
        group = root["data"][name]
        time_s = np.asarray(group["wrench_time_stamps_0"], dtype=np.float64).reshape(-1)
        wrench = np.asarray(group["wrench_left_0"], dtype=np.float64)
        smooth = time_based_moving_average(wrench, time_s, SMOOTH_S)
        force = np.linalg.norm(smooth[:, :3], axis=1)
        raw = np.linalg.norm(wrench[:, :3], axis=1)
        start = time_s[0] + pad_s
        take = time_s >= start
        seconds, duration = in_band_seconds(force[take], time_s[take])
        raw_seconds, _ = in_band_seconds(raw[take], time_s[take])
        rows.append(
            {
                "episode": name,
                "in_band_s": seconds,
                "demo_s": duration,
                "fraction": seconds / duration if duration else 0.0,
                "raw_in_band_s": raw_seconds,
            }
        )
    seconds = np.array([row["in_band_s"] for row in rows], dtype=np.float64)
    q25, med, q75 = np.quantile(seconds, [0.25, 0.5, 0.75])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"n {len(rows)} median {med:.2f} IQR {q75 - q25:.2f} "
        f"min {seconds.min():.2f} max {seconds.max():.2f} "
        f"spread {seconds.max() - seconds.min():.2f}"
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
