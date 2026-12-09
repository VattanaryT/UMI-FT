"""Policy on the ep9 training window for pe_guard h0-h6. No robot.

The runner option plays POLICY_LOOKBACK_S of recorded TCP ending at the start
index. The policy window is the last ~4 s of that playback, which is the
training window. This script queries that window in the open loop.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import zarr

os.environ.setdefault("UMIFT_MOLD_LOCAL_POS", "1")
os.environ.setdefault(
    "UMIFT_MOLD_LOCAL_ZARR",
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/"
    "r4vt_field_v2n_v3r_liftos/acp_replay_buffer.zarr",
)

from surface.backends.hardware.policy_start_pose import (
    POLICY_LOOKBACK_S,
    demo_lookback_poses,
)
from PyriteUtility.pytorch_utils.model_io import load_policy
from surface.backends.replay.hover_h0_checks import CKPT, ROLLOUT, ZARR, _demo_obs, _predict, _steps, _window

START = 1220
SLOW = 2.0
N_HORIZONS = 7


def _nearest(times, stamp):
    return int(np.argmin(np.abs(np.asarray(times).reshape(-1) - float(stamp))))


def _matched_indices(ep):
    source = zarr.open_group(str(ROLLOUT), mode="r")
    names = sorted(
        (key for key in source.keys() if str(key).startswith("horizon_")),
        key=lambda name: int(str(name).split("_")[1]),
    )[:N_HORIZONS]
    demo_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    origin = float(demo_t[START])
    t0 = float(np.asarray(source[names[0]]["action"]["timestamps_s"]).reshape(-1)[0])
    indices = []
    for name in names:
        stamp = float(np.asarray(source[name]["action"]["timestamps_s"]).reshape(-1)[0])
        indices.append(_nearest(demo_t, origin + (stamp - t0) / SLOW))
    return indices


def _labels(ep, index, steps):
    times = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    v2 = np.asarray(ep["fixb_v_par_0"])[:, 1]
    dn = np.asarray(ep["fixb_delta_n_0"]).reshape(-1)
    query = float(times[index])
    out_v = []
    out_n = []
    for k in range(steps):
        at = _nearest(times, query + k / 15.0)
        out_v.append(float(v2[at]))
        out_n.append(float(dn[at]) * 1000.0)
    return np.asarray(out_v), np.asarray(out_n)


def _span_mm(obs):
    pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    return float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0)) * 1000.0)


def _first_training_index(ep, shape_meta):
    sparse = shape_meta["sample"]["obs"]["sparse"]
    robot_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    wrench_t = np.asarray(ep["wrench_time_stamps_0"]).reshape(-1)
    rgb_t = np.asarray(ep["rgb_time_stamps_0"]).reshape(-1)
    streams = (
        (robot_t, sparse["robot0_eef_pos"]),
        (wrench_t, sparse["robot0_eef_wrench_left"]),
        (rgb_t, sparse["rgb_0"]),
    )
    start_time = float(robot_t[0])
    for times, spec in streams:
        start_id = int(spec["horizon"]) * int(spec["down_sample_steps"]) + 1
        start_id = min(start_id, len(times) - 1)
        start_time = max(start_time, float(times[start_id]))
    return int(np.searchsorted(robot_t, start_time)), start_time


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, shape_meta = load_policy(str(CKPT), device)
    ep = zarr.open_group(str(ZARR), mode="r")["data"]["episode_9"]
    indices = _matched_indices(ep)
    print(
        "Demo lookback is the recorded TCP for "
        f"{POLICY_LOOKBACK_S:.0f}s ending at the query. "
        "The policy sees the training window inside that playback."
    )
    print("h  idx   step  v2_cmd   v2_lbl   dn_mm   dn_lbl   span_mm")
    for horizon, index in enumerate(indices):
        played, _stamps, hold_s = demo_lookback_poses(ZARR, 9, index, POLICY_LOOKBACK_S)
        obs = _demo_obs(ep, shape_meta, index)
        v2, dn = _steps(_predict(policy, obs, device))
        label_v, label_n = _labels(ep, index, len(v2))
        span = _span_mm(obs)
        path_mm = float(np.linalg.norm(played[-1, :3] - played[0, :3]) * 1000.0)
        for step, (cmd_v, cmd_n, lab_v, lab_n) in enumerate(
            zip(v2, dn * 1000.0, label_v, label_n)
        ):
            print(
                f"{horizon:d}  {index:4d}  {step:d}    "
                f"{cmd_v:+7.3f}  {lab_v:+7.3f}  {cmd_n:+6.1f}  {lab_n:+6.1f}  "
                f"{span:6.1f}  path {path_mm:.0f}  hold {hold_s:.2f}s"
            )

    print("\n== start-index 0 hold vs training padding ==")
    sparse = shape_meta["sample"]["obs"]["sparse"]
    robot_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    pose0, pose_pad = _window(
        robot_t,
        np.asarray(ep["ts_pose_fb_0"]),
        float(robot_t[0]),
        sparse["robot0_eef_pos"]["horizon"],
        sparse["robot0_eef_pos"]["down_sample_steps"],
    )
    first, first_t = _first_training_index(ep, shape_meta)
    hold = _demo_obs(ep, shape_meta, 0)
    real = _demo_obs(ep, shape_meta, first)
    hold_v, hold_n = _steps(_predict(policy, hold, device))
    real_v, real_n = _steps(_predict(policy, real, device))
    hold_lab_v, hold_lab_n = _labels(ep, 0, 1)
    real_lab_v, real_lab_n = _labels(ep, first, 1)
    print(
        f"index 0 repeats the first pose: padded={pose_pad}, "
        f"unique rows={len(np.unique(np.round(pose0, 6), axis=0))}, "
        f"span {_span_mm(hold):.2f} mm"
    )
    print(
        f"sampler first query is robot index {first} at t={first_t - robot_t[0]:.2f}s, "
        f"span {_span_mm(real):.1f} mm. Training does not query the padded prefix."
    )
    print(
        f"hold/pad step0  v2 {hold_v[0]:+.3f} (label {hold_lab_v[0]:+.3f})  "
        f"dn {hold_n[0] * 1000:+.1f} mm (label {hold_lab_n[0]:+.1f})"
    )
    print(
        f"first real step0 v2 {real_v[0]:+.3f} (label {real_lab_v[0]:+.3f})  "
        f"dn {real_n[0] * 1000:+.1f} mm (label {real_lab_n[0]:+.1f})"
    )


if __name__ == "__main__":
    main()
