"""Replace a press window's observation history with the hardware start hold.

Pose, RGB, and mold-geom history become the current step. The whole wrist-wrench window,
including the current sample, is redrawn from the unloaded h0 measurement.
The action label is not an input, so it stays put.
"""

from __future__ import annotations

import numpy as np

# 2026-11-24_liftos_hw_pe_guard horizon_0 obs_policy robot0_eef_wrench_left.
# 118 steps. |F| mean 0.521 N (about 0.4 N). Per-axis sample, ddof 0.
HOLD_WRENCH_MEAN = np.array(
    [-0.08380536, 0.01104782, 0.42815029, -0.0072417, 0.00618778, -0.12300078],
    dtype=np.float64,
)
HOLD_WRENCH_STD = np.array(
    [0.23834625, 0.16846602, 0.12454307, 0.00444129, 0.00563907, 0.00510515],
    dtype=np.float64,
)

DN_DIM = 2
PRESS_STEPS = 4
# Action rows are ~200 Hz. A stroke is a press run of at least 0.2 s.
# Its start is the first 0.25 s of that run.
STROKE_MIN_SAMPLES = 40
STROKE_EDGE_SAMPLES = 50


def label_presses(action, n_steps: int = PRESS_STEPS) -> bool:
    dn = np.asarray(action)[: int(n_steps), DN_DIM]
    return bool(dn.size and np.any(dn < 0))


def stroke_start_mask(dn, min_samples: int = STROKE_MIN_SAMPLES, edge: int = STROKE_EDGE_SAMPLES):
    """True on the opening of a δn < 0 run. Short blips are not strokes."""
    series = np.asarray(dn).reshape(-1)
    neg = series < 0
    change = np.diff(neg.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(change == 1)
    ends = np.flatnonzero(change == -1)
    mask = np.zeros(series.shape[0], dtype=bool)
    for start, end in zip(starts, ends):
        if end - start < int(min_samples):
            continue
        mask[start : min(start + int(edge), end)] = True
    return mask


def _history_to_current(value) -> None:
    if len(value) > 1:
        value[:-1] = value[-1]


def _write(value, noise) -> None:
    if isinstance(value, np.ndarray):
        value[:] = np.asarray(noise, dtype=value.dtype)
        return
    import torch

    value.copy_(torch.as_tensor(noise, dtype=value.dtype, device=value.device))


def apply_hold_start(obs, rng) -> None:
    """In place. History pose, RGB, and mold geom match the current step. Wrench is the hold.

    The normalizer pass drops rgb. Missing keys are left alone.
    """
    for key in ("robot0_eef_pos", "robot0_eef_rot_axis_angle", "rgb_0", "robot0_mold_geom"):
        if key in obs:
            _history_to_current(obs[key])
    wrench = obs.get("robot0_eef_wrench_left")
    if wrench is None:
        return
    noise = rng.normal(HOLD_WRENCH_MEAN, HOLD_WRENCH_STD, size=tuple(wrench.shape))
    _write(wrench, noise)


def augment_if_qualified(obs, action, stroke_start, rng, p: float = 0.15) -> bool:
    if not (label_presses(action) or stroke_start):
        return False
    if float(rng.random()) >= float(p):
        return False
    apply_hold_start(obs, rng)
    return True


def draws_augment(idx: int, prob: float, seed: int) -> bool:
    return bool(np.random.default_rng(int(seed) + int(idx)).random() < float(prob))
