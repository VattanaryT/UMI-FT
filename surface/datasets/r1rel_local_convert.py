"""Position conversion for r1rel-local training samples.

Reads no mesh and imports no field code. The follow frame is the stored
``mold_R_follow_0`` array. Rotation stays the stock TCP-relative product.
"""

from __future__ import annotations

import numpy as np

from PyriteConfig.tasks.umift.umift_type_conversions import (
    action21_postprocess,
    action21_to_action_sample,
    obs_to_obs_sample,
)

_CARRY = None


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
    """Map a local action back to fixture SE3s. Positions always use ``R_carry``."""
    if len(id_list) != 1:
        raise RuntimeError("r1rel-local is one arm")
    arm = int(id_list[0])
    SE3 = current_SE3[arm]
    absolute, virtual, stiffness, eoat = action21_postprocess(
        action, current_SE3, id_list, fix_orientation=False
    )
    # R_carry is the follow frame, looked up at the measured TCP. Commanded
    # mode replaces only this position origin.
    from surface.backends.hardware.cmd_base import compose_translation

    p_now = compose_translation(np.asarray(SE3[:3, 3], dtype=np.float64))
    R = np.asarray(R_carry, dtype=np.float64).reshape(3, 3)
    for mats, col in ((absolute[arm], 0), (virtual[arm], 9)):
        p_rel = np.asarray(action[..., col : col + 3], dtype=np.float64)
        mats[..., :3, 3] = p_now + (R @ p_rel.T).T
    if fix_orientation:
        absolute[arm][..., :3, :3] = current_SE3[:3, :3]
        virtual[arm][..., :3, :3] = current_SE3[:3, :3]
    return absolute, virtual, stiffness, eoat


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
