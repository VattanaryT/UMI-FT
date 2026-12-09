"""Sealed packer follow frames for the v4 field-frame action.

Same foot and rate limit as the lookup that passed the r1rel-local replay:
centered 0.1 s Savitzky-Golay, closest point, 15 mm RGB-interval hop repair,
then a 180 deg/s follow seeded with the first TCP rotation.
"""

from __future__ import annotations

import numpy as np

FOLLOW_OMEGA_DEG_S = 180.0
_TANGENT_FLIP = np.diag([-1.0, -1.0, 1.0])
_PACK_WINDOW_S = 0.1
_PACK_HOP_M = 0.015


def tangent_flip(frame: np.ndarray) -> np.ndarray:
    rotation = np.asarray(frame, dtype=np.float64)
    single = rotation.ndim == 2
    flipped = rotation.reshape(-1, 3, 3) @ _TANGENT_FLIP
    return flipped[0] if single else flipped


def _rotation_angle(rel: np.ndarray) -> float:
    cosine = (float(np.trace(rel)) - 1.0) * 0.5
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def closer_tangent(prev: np.ndarray, live: np.ndarray) -> np.ndarray:
    prev = np.asarray(prev, dtype=np.float64).reshape(3, 3)
    live = np.asarray(live, dtype=np.float64).reshape(3, 3)
    flipped = tangent_flip(live)
    if _rotation_angle(prev.T @ flipped) < _rotation_angle(prev.T @ live):
        return flipped
    return live.copy()


def step_toward(prev: np.ndarray, target: np.ndarray, max_rad: float) -> np.ndarray:
    prev = np.asarray(prev, dtype=np.float64).reshape(3, 3)
    target = np.asarray(target, dtype=np.float64).reshape(3, 3)
    rel = prev.T @ target
    angle = _rotation_angle(rel)
    if angle <= max_rad or angle < 1e-12:
        return target.copy()
    skew = np.array(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]],
        dtype=np.float64,
    )
    if float(np.linalg.norm(skew)) < 1e-6:
        from scipy.spatial.transform import Rotation

        rotvec = Rotation.from_matrix(rel).as_rotvec()
        length = float(np.linalg.norm(rotvec))
        delta = Rotation.from_rotvec(rotvec * (max(float(max_rad), 0.0) / max(length, 1e-12))).as_matrix()
        return prev @ delta
    axis = skew / max(float(np.linalg.norm(skew)), 1e-12)
    step = max(float(max_rad), 0.0)
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    delta = np.eye(3) + np.sin(step) * k + (1.0 - np.cos(step)) * (k @ k)
    return prev @ delta


def follow_step(prev: np.ndarray, live: np.ndarray, dt_s: float, omega_deg_s: float | None = None) -> np.ndarray:
    omega = FOLLOW_OMEGA_DEG_S if omega_deg_s is None else float(omega_deg_s)
    target = closer_tangent(prev, live)
    return step_toward(prev, target, np.deg2rad(omega) * max(float(dt_s), 0.0))


def follow_frames(
    field: np.ndarray,
    timestamps: np.ndarray,
    seed: np.ndarray,
    omega_deg_s: float | None = None,
) -> np.ndarray:
    """Follow the field. ``out[0]`` is ``seed`` (the measured TCP at the first sample)."""
    frames = np.asarray(field, dtype=np.float64).reshape(-1, 3, 3)
    times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(frames) != len(times):
        raise RuntimeError(f"field {len(frames)} != timestamps {len(times)}")
    out = np.empty_like(frames)
    out[0] = np.asarray(seed, dtype=np.float64).reshape(3, 3)
    for i in range(1, len(frames)):
        out[i] = follow_step(out[i - 1], frames[i], float(times[i] - times[i - 1]), omega_deg_s)
    return out


def packer_field_frames(mold, position, timestamps, rgb_times):
    """Field frames at the smoothed TCP foot. ``mold`` provides ``project`` and ``query``."""
    from scipy.signal import savgol_filter

    position = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(position) != len(timestamps):
        raise RuntimeError(f"tcp {len(position)} != times {len(timestamps)}")
    if len(position) == 0:
        return np.zeros((0, 3, 3))
    if len(position) < 2:
        return np.asarray(mold.query(position)["R"], dtype=np.float64).reshape(1, 3, 3)
    dt = float(np.median(np.diff(timestamps)))
    win = max(5, int(round(_PACK_WINDOW_S / max(dt, 1e-6))) | 1)
    smoothed = position.copy() if len(position) <= win else savgol_filter(position, win, 2, axis=0)
    foot = mold.project(smoothed)
    rgb = np.asarray([] if rgb_times is None else rgb_times, dtype=np.float64).reshape(-1)
    rgb = rgb[(rgb >= timestamps[0] - 1e-9) & (rgb <= timestamps[-1] + 1e-9)]
    if len(rgb) >= 2:
        ir = np.clip(np.searchsorted(timestamps, rgb), 0, len(position) - 1)
        j1 = np.minimum(np.arange(len(ir)) + 1, len(ir) - 1)
        excess = np.linalg.norm(foot[ir[j1]] - foot[ir], axis=1) - np.linalg.norm(
            smoothed[ir[j1]] - smoothed[ir], axis=1
        )
        for k in np.flatnonzero(excess > _PACK_HOP_M):
            a, b = int(ir[k]), int(ir[j1][k])
            for i in range(a + 1, b + 1):
                foot[i] = mold.project((foot[i - 1] + (smoothed[i] - smoothed[i - 1]))[None])[0]
    return np.asarray(mold.query(foot)["R"], dtype=np.float64).reshape(-1, 3, 3)


_STOCK_POSTPROCESS = None


def bind_stock(fn):
    """Keep the unpatched postprocess. ``to_global`` calls this, not the installed hook."""
    global _STOCK_POSTPROCESS
    if _STOCK_POSTPROCESS is None:
        _STOCK_POSTPROCESS = fn
    return _STOCK_POSTPROCESS


def to_global(action, current_SE3, id_list, R_carry, fix_orientation=False):
    """Map a field-frame action back to SE3s. Equal frames return the stock postprocess."""
    if _STOCK_POSTPROCESS is None:
        raise RuntimeError("v4 stock postprocess was not bound; not sending")
    action21_postprocess = _STOCK_POSTPROCESS

    if len(id_list) != 1:
        raise RuntimeError("v4 field frame is one arm")
    arm = int(id_list[0])
    SE3 = current_SE3[arm]
    if np.array_equal(np.ascontiguousarray(R_carry), np.ascontiguousarray(SE3[:3, :3])):
        return action21_postprocess(action, current_SE3, id_list, fix_orientation)
    absolute, virtual, stiffness, eoat = action21_postprocess(
        action, current_SE3, id_list, fix_orientation=False
    )
    p_now = np.asarray(SE3[:3, 3], dtype=np.float64)
    R = np.asarray(R_carry, dtype=np.float64).reshape(3, 3)
    for mats, col in ((absolute[arm], 0), (virtual[arm], 9)):
        p_rel = np.asarray(action[..., col : col + 3], dtype=np.float64)
        mats[..., :3, 3] = p_now + (R @ p_rel.T).T
    if fix_orientation:
        absolute[arm][..., :3, :3] = current_SE3[:3, :3]
        virtual[arm][..., :3, :3] = current_SE3[:3, :3]
    return absolute, virtual, stiffness, eoat


def episode_follow(mold, pose7, timestamps, rgb_times) -> np.ndarray:
    """``(N, 3, 3)`` follow frame on the robot-time grid. Seed is the first TCP rotation."""
    from surface.labels.fixb_labels import pose7_to_Rp

    rotation, position = pose7_to_Rp(pose7)
    field = packer_field_frames(mold, position, timestamps, rgb_times)
    return follow_frames(field, timestamps, rotation[0])
