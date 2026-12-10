#!/usr/bin/env python3
"""Fit one r1rel-local v2 normalizer. New pickle only.

Action range dims use the 0.5–99.5 percentile, except t2 (dims 1 and 10),
whose range is the 1 s low-pass of those columns. Does not write the
5dc6c3000974 pickle or anything under r1rel_local/.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np
import zarr
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from diffusion_policy.common.normalize_util import (
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_range_normalizer_from_stat,
)
from diffusion_policy.model.common.normalizer import LinearNormalizer

from surface.datasets.fixb_oct_v35_r1rel_normalizer import _fit_action, _sanity
from surface.datasets.r1rel_local_dataset import UmiFTDatasetR1RelLocal

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CFG = ROOT / "PyriteML" / "diffusion_policy" / "config"
SCRIPTS_CFG = Path(__file__).resolve().parents[1] / "configs"
ASSETS = Path(__file__).resolve().parent / "assets" / "normalizers"
ZARR = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/r1rel_local_v2_anchor/acp_replay_buffer.zarr"
)
LONG_DT = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/shared/long_dt_gt_100ms.npz"
)
STEM = "oct_v35_h4s_r1rel_local_v2_action_pose_normalizer"
PLACEHOLDER = ASSETS / "oct_v35_h4s_r1rel_local_action_pose_normalizer_5dc6c3000974.pkl"
PLACEHOLDER_SHA = "5dc6c30009740ccab95f9a6c72920adb96f03ec42cadb4d7e3ec8f61e480fec7"
LATERAL_DIMS = (1, 10)
LATERAL_WINDOW_S = 1.0


def lowpass_lateral(action: np.ndarray, dt_s: float, window_s: float = LATERAL_WINDOW_S) -> np.ndarray:
    """Centered moving average on the t2 columns. Other columns stay raw."""
    out = np.array(action, dtype=np.float32, copy=True)
    if out.shape[0] < 2 or dt_s <= 0:
        return out
    width = max(1, int(round(window_s / dt_s)))
    if width % 2 == 0:
        width += 1
    if width <= 1:
        return out
    kernel = np.ones(width, dtype=np.float64) / width
    for col in LATERAL_DIMS:
        out[:, col] = np.convolve(out[:, col], kernel, mode="same").astype(np.float32)
    return out


def _rgb_dt(zarr_path: str) -> float:
    group = zarr.open(zarr_path, "r")["data"]["episode_0"]
    times = np.asarray(group["rgb_time_stamps_0"], dtype=np.float64).reshape(-1)
    return float(np.median(np.diff(times)))


def _span(values: np.ndarray) -> float:
    lo, hi = np.percentile(values, [0.5, 99.5])
    return float(hi - lo)


def main() -> int:
    import sys

    zarr_path = sys.argv[1] if len(sys.argv) > 1 else ZARR
    long_dt = sys.argv[2] if len(sys.argv) > 2 else LONG_DT
    stem = sys.argv[3] if len(sys.argv) > 3 else STEM
    dt_s = _rgb_dt(zarr_path)
    print(f"[dt] rgb median {dt_s * 1e3:.2f} ms  window {LATERAL_WINDOW_S:.1f} s", flush=True)
    with initialize_config_dir(version_base=None, config_dir=str(TRAIN_CFG)):
        cfg = compose(
            config_name="train_umift_workspace",
            overrides=[
                f"hydra.searchpath=[file://{SCRIPTS_CFG}]",
                "task=umift_oct_fixb_r1rel_h4s",
            ],
        )
    task = OmegaConf.to_container(cfg.task, resolve=True)
    sample = task["shape_meta"]["sample"]
    if int(sample["action"]["sparse"]["horizon"]) != 64:
        raise RuntimeError("expected action horizon 64")
    ds = UmiFTDatasetR1RelLocal(
        shape_meta=task["shape_meta"],
        dataset_path=zarr_path,
        action_normalizer_path=str(PLACEHOLDER),
        action_normalizer_sha256=PLACEHOLDER_SHA,
        action_normalizer_role="r1rel",
        long_dt_mask_path=long_dt,
        exclude_episodes=[],
        exclusion_stats_path=str(Path(zarr_path).parent / "fit_exclusion_stats.json"),
        pose_jump_flag_path=None,
        sparse_query_frequency_down_sample_steps=2,
        action_padding=True,
        temporally_independent_normalization=False,
        seed=42,
        val_ratio=0.10,
        normalize_wrench=True,
        action_gap_threshold_mult=3.0,
        scan_pre_first_fill="zeros",
        max_abs_pos_m=2.0,
        lateral_offset_m=0.0,
        lateral_offset_prob=0.0,
    )
    _sanity(ds)
    ds.sampler.ignore_rgb(True)
    actions = []
    smoothed = []
    positions = []
    rotations = []
    n = len(ds.sampler.indices)
    for i in range(n):
        item = ds[i]
        action = item["action"]["sparse"].numpy()
        actions.append(np.asarray(action, dtype=np.float32))
        smoothed.append(lowpass_lateral(action, dt_s))
        positions.append(item["obs"]["sparse"]["robot0_eef_pos"].numpy().astype(np.float32))
        rot = item["obs"]["sparse"]["robot0_eef_rot_axis_angle"].numpy()
        rotations.append(np.asarray(rot, dtype=np.float32).reshape(-1, rot.shape[-1]))
        if i % 4000 == 0:
            print(f"[collect] {i}/{n}", flush=True)
    raw_rows = np.concatenate(actions, axis=0)
    smooth_rows = np.concatenate(smoothed, axis=0)
    fit_rows = raw_rows.copy()
    for col in LATERAL_DIMS:
        fit_rows[:, col] = smooth_rows[:, col]
        raw_span = _span(raw_rows[:, col])
        smooth_span = _span(smooth_rows[:, col])
        scale = 2.0 / max(smooth_span, 1e-8)
        high = raw_rows[:, col] - smooth_rows[:, col]
        print(
            f"[lateral dim {col}] raw_span {raw_span:.4f} m  lowpass_span {smooth_span:.4f} m  "
            f"highpass_norm_rms {float(np.sqrt(np.mean((high * scale) ** 2))):.3f}",
            flush=True,
        )
    saved = LinearNormalizer()
    saved["action"] = _fit_action(fit_rows)
    saved["robot0_eef_pos"] = get_range_normalizer_from_stat(
        array_to_stats(np.concatenate(positions, axis=0))
    )
    saved["robot0_eef_rot_axis_angle"] = get_identity_normalizer_from_stat(
        array_to_stats(np.concatenate(rotations, axis=0))
    )
    blob = pickle.dumps(saved)
    digest = hashlib.sha256(blob).hexdigest()
    final = ASSETS / f"{stem}_{digest[:12]}.pkl"
    if final.exists():
        raise RuntimeError(f"refusing to overwrite {final}")
    if final.name.startswith("oct_v35_h4s_r1rel_local_action_pose_normalizer_5dc6c3000974"):
        raise RuntimeError("refusing to write the r1rel_local pickle")
    final.write_bytes(blob)
    print(f"[wrote] {final}")
    print(f"[sha256] {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
