"""r1rel positions in a rate-limited field frame. Rotation stays TCP-relative.

Position of the command, the virtual target, and the pose history is
``R_follow(t).T @ (p - p(t))``, using the query-time follow frame only.
Rotation stays the r1rel / v3r product ``R_tcp(t).T @ R_tcp(t+k)``.
When that frame is exactly ``R_tcp``, both directions call the stock
r1rel functions and return those arrays unchanged.

``carry_frames`` is the old hold-until-return rule and stays for comparison.
``follow_frames`` flips a live tangent that is a nearer 180° about n, then
slerps toward that frame at ``FOLLOW_OMEGA_DEG_S``. The runner seeds the
output from the measured TCP.

Does not edit ``action21_to_action_sample`` or ``action21_postprocess``.
"""

from __future__ import annotations

import os
import time

import numpy as np

from field_v2 import CARRY_DEG, carry_frames
from PyriteConfig.tasks.umift.umift_type_conversions import (
    action21_postprocess,
    action21_to_action_sample,
    obs_to_obs_sample,
)

_STOCK_POSTPROCESS = action21_postprocess
_CARRY = None  # contextvars.ContextVar, created on first use so import stays light
# 180 deg/s is 0.9 deg on a 5 ms sample. 90 deg/s leaves >30 deg gaps for longer than 1 s.
FOLLOW_OMEGA_DEG_S = 180.0
_TANGENT_FLIP = np.diag([-1.0, -1.0, 1.0])


def _carry_var():
    global _CARRY
    if _CARRY is None:
        import contextvars

        _CARRY = contextvars.ContextVar("r1rel_local_R", default=None)
    return _CARRY


def same_rotation(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(np.ascontiguousarray(a), np.ascontiguousarray(b))


def robot_index_at_rgb(rgb_times, robot_times, rgb_id: int) -> int:
    """Same searchsorted the sampler uses for the robot stream."""
    query_time = np.squeeze(rgb_times)[int(rgb_id)]
    return int(np.searchsorted(np.squeeze(robot_times), query_time))


def local_action(action_sparse, id_list, base_pose, R_carry):
    """Relative action21. Positions in ``R_carry``; rotation, stiffness, gripper copied from stock."""
    if len(id_list) != 1:
        raise RuntimeError("r1rel-local is one arm")
    stock = action21_to_action_sample(action_sparse, [], id_list, base_pose)
    R_now = np.asarray(base_pose[0][:3, :3])
    if same_rotation(R_carry, R_now):
        return stock
    sparse = np.array(stock["sparse"], copy=True)
    p_now = np.asarray(base_pose[0][:3, 3], dtype=np.float64)
    R = np.asarray(R_carry, dtype=np.float64).reshape(3, 3)
    for col in (0, 9):
        p = np.asarray(action_sparse[:, col : col + 3], dtype=np.float64)
        delta = (R.T @ (p - p_now).T).T
        sparse[:, col : col + 3] = delta.astype(sparse.dtype, copy=False)
    return {"sparse": sparse, "dense": stock["dense"]}


def rebase_eef_pos(pos_tcp_rel, R_now, R_carry):
    """Map TCP-relative history positions into the carried frame. One matrix for the window."""
    if same_rotation(R_carry, R_now):
        return pos_tcp_rel
    pos = np.asarray(pos_tcp_rel, dtype=np.float64)
    out = (np.asarray(R_carry, dtype=np.float64).reshape(3, 3).T @ (np.asarray(R_now, dtype=np.float64) @ pos.T)).T
    return out.astype(pos_tcp_rel.dtype, copy=False)


def to_global(action, current_SE3, id_list, R_carry, fix_orientation=False):
    """Map a local action back to fixture SE3s. Equal frames return the stock postprocess."""
    if len(id_list) != 1:
        raise RuntimeError("r1rel-local is one arm")
    arm = int(id_list[0])
    SE3 = current_SE3[arm]
    if same_rotation(R_carry, np.asarray(SE3[:3, :3])):
        return _STOCK_POSTPROCESS(action, current_SE3, id_list, fix_orientation)
    absolute, virtual, stiffness, eoat = _STOCK_POSTPROCESS(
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


def step_carry(prev_carry, prev_tool, field, tool):
    """One step of ``carry_frames``. Holds the previous frame on a field jump the tool did not make."""
    field = np.asarray(field, dtype=np.float64).reshape(3, 3)
    tool = np.asarray(tool, dtype=np.float64).reshape(3, 3)
    if prev_carry is None:
        return field.copy()
    frames = np.stack([np.asarray(prev_carry, dtype=np.float64).reshape(3, 3), field])
    tools = np.stack([np.asarray(prev_tool, dtype=np.float64).reshape(3, 3), tool])
    return np.array(carry_frames(frames, tools)[-1], copy=True)


def tangent_flip(frame: np.ndarray) -> np.ndarray:
    """Rotate 180° about n. Columns are t1, t2, n, so t1 and t2 change sign."""
    rotation = np.asarray(frame, dtype=np.float64)
    single = rotation.ndim == 2
    flipped = rotation.reshape(-1, 3, 3) @ _TANGENT_FLIP
    return flipped[0] if single else flipped


def _rotation_angle(rel: np.ndarray) -> float:
    cosine = (float(np.trace(rel)) - 1.0) * 0.5
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def closer_tangent(prev: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Use the live frame, or its tangent flip, whichever is nearer the previous output."""
    prev = np.asarray(prev, dtype=np.float64).reshape(3, 3)
    live = np.asarray(live, dtype=np.float64).reshape(3, 3)
    flipped = tangent_flip(live)
    if _rotation_angle(prev.T @ flipped) < _rotation_angle(prev.T @ live):
        return flipped
    return live.copy()


def step_toward(prev: np.ndarray, target: np.ndarray, max_rad: float) -> np.ndarray:
    """Slerp ``prev`` toward ``target`` by at most ``max_rad`` radians."""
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
    """One rate-limited step. ``prev`` is the seeded output, not the previous field."""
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


_online = {"R_carry": None, "t": None}
_field = None


def reset_online_carry() -> None:
    _online["R_carry"] = None
    _online["t"] = None


def online_carry(SE3, field_R):
    """Rate-limited follow. The first call returns the measured TCP and does not slew."""
    now = time.monotonic()
    tool = np.asarray(SE3[:3, :3], dtype=np.float64).reshape(3, 3)
    if _online["R_carry"] is None:
        _online["R_carry"] = tool.copy()
        _online["t"] = now
        return _online["R_carry"]
    dt = now - float(_online["t"])
    _online["t"] = now
    _online["R_carry"] = follow_step(_online["R_carry"], field_R, dt)
    return _online["R_carry"]


def _field_query(p):
    global _field
    if _field is None:
        from pathlib import Path

        from fixb_field import FixBMoldField

        path = os.environ.get(
            "UMIFT_R1REL_LOCAL_FIELD",
            "/mnt/data/umidata/ft/mold_aware_datasets/"
            "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz",
        )
        _field = FixBMoldField(Path(path))
    geom = _field.query(np.asarray(p, dtype=np.float64).reshape(3))
    return np.asarray(geom["R"], dtype=np.float64).reshape(3, 3)


def action21_postprocess_local(action, current_SE3, id_list, fix_orientation=False):
    """Drop-in postprocess. Flag off, or a carry frame equal to the TCP, is the stock function."""
    if os.environ.get("UMIFT_R1REL_LOCAL") != "1":
        return _STOCK_POSTPROCESS(action, current_SE3, id_list, fix_orientation)
    arm = int(id_list[0])
    SE3 = current_SE3[arm]
    R_carry = online_carry(SE3, _field_query(SE3[:3, 3]))
    return to_global(action, current_SE3, id_list, R_carry, fix_orientation)


def install_postprocess():
    """Point the type-conversion module at the local postprocess. Call before the controller is built."""
    import PyriteConfig.tasks.umift.umift_type_conversions as conversions

    conversions.action21_postprocess = action21_postprocess_local
    return action21_postprocess_local


def obs_local(
    obs_sparse,
    obs_dense,
    shape_meta,
    reshape_mode,
    id_list,
    ignore_rgb=False,
    SE3_fixture_from_world=None,
):
    processed, base = obs_to_obs_sample(
        obs_sparse,
        obs_dense,
        shape_meta,
        reshape_mode,
        id_list,
        ignore_rgb=ignore_rgb,
        SE3_fixture_from_world=SE3_fixture_from_world,
    )
    R = _carry_var().get()
    if R is None or len(base) != 1:
        return processed, base
    pos = processed["sparse"]["robot0_eef_pos"]
    processed["sparse"]["robot0_eef_pos"] = rebase_eef_pos(pos, base[0][:3, :3], R)
    return processed, base


def action_local(action_sparse, action_dense, id_list, base_pose):
    R = _carry_var().get()
    if R is None:
        return action21_to_action_sample(action_sparse, action_dense, id_list, base_pose)
    return local_action(action_sparse, id_list, base_pose, R)


def set_query_carry(R):
    return _carry_var().set(R)


def reset_query_carry(token) -> None:
    _carry_var().reset(token)
