"""Live follow-frame decode for the v4 field policy.

Training reads the sealed follow npz. This module is the same packer, queried
from the right-base TCP the runner has. UMIFT_V4_FIELD=1 turns it on.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from surface.field.v4_field_frames import (
    FOLLOW_OMEGA_DEG_S,
    bind_stock,
    follow_frames,
    packer_field_frames,
    to_global,
)

_STOCK = None
_field = None
_last_decode_R = None
_PACK_AHEAD_S = 0.05
_JUMP_REJECT_M = 0.010
DECODE_FIELD_MAX_DEG = 60.0
DEFAULT_FIELD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
_packer = {
    "p": None,
    "R_tcp": None,
    "t": None,
    "rgb": None,
    "R_field": None,
    "R_follow": None,
    "ready": 0,
    "foot": None,
    "sealed": False,
    "query_t": None,
}


def enabled() -> bool:
    return os.environ.get("UMIFT_V4_FIELD", "").strip().lower() in ("1", "true", "yes", "on")


def _mold():
    global _field
    if _field is None:
        from surface.field.fixb_field import FixBMoldField

        path = os.environ.get("UMIFT_V4_FIELD_NPZ", DEFAULT_FIELD)
        _field = FixBMoldField(Path(path))
    return _field


def reset_online_carry() -> None:
    for key, value in (
        ("p", None),
        ("R_tcp", None),
        ("t", None),
        ("rgb", None),
        ("R_field", None),
        ("R_follow", None),
        ("ready", 0),
        ("foot", None),
        ("sealed", False),
        ("query_t", None),
    ):
        _packer[key] = value


def _ready_count(times, rgb, sealed):
    count = len(times)
    if sealed or count == 0:
        return count
    if rgb is None or len(rgb) < 2:
        return 0
    last = float(times[-1]) - _PACK_AHEAD_S
    ready = 0
    for i in range(count):
        if float(times[i]) > last:
            break
        if int(np.searchsorted(rgb, float(times[i]), side="right")) >= len(rgb):
            break
        ready = i + 1
    return ready


def _rebuild(seal: bool) -> None:
    position = _packer["p"]
    times = _packer["t"]
    frames = packer_field_frames(_mold(), position, times, _packer["rgb"])
    follow = follow_frames(frames, times, _packer["R_tcp"][0], FOLLOW_OMEGA_DEG_S)
    _packer["R_field"] = frames
    _packer["R_follow"] = follow
    _packer["ready"] = _ready_count(times, _packer["rgb"], seal or _packer["sealed"])


def ingest_base_poses(pose7_base, robot_times, rgb_times) -> None:
    """Append right-base TCP and rebuild the packer on the prefix seen so far."""
    from surface.labels.fixb_labels import pose7_to_Rp
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from PyriteEnvSuites.env_runners.umift_env_runner import pose7_batch_to_fixture

    pose7 = np.asarray(pose7_base, dtype=np.float64).reshape(-1, 7)
    times = np.asarray(robot_times, dtype=np.float64).reshape(-1)
    if len(pose7) != len(times) or len(pose7) == 0:
        return
    T = load_workcell_extrinsics().T_fixture_from_right_base
    R_fix, p_fix = pose7_to_Rp(pose7_batch_to_fixture(pose7, T))
    rgb = None if rgb_times is None else np.asarray(rgb_times, dtype=np.float64).reshape(-1)
    if _packer["p"] is None:
        keep = np.ones(len(times), dtype=bool)
        keep[1:] = np.diff(times) > 1e-6
        _packer["p"] = p_fix[keep]
        _packer["R_tcp"] = R_fix[keep]
        _packer["t"] = times[keep]
        _packer["rgb"] = rgb
    else:
        new = times > float(_packer["t"][-1]) + 1e-6
        if np.any(new):
            _packer["p"] = np.concatenate([_packer["p"], p_fix[new]])
            _packer["R_tcp"] = np.concatenate([_packer["R_tcp"], R_fix[new]])
            _packer["t"] = np.concatenate([_packer["t"], times[new]])
        if rgb is not None:
            _packer["rgb"] = rgb
    _rebuild(seal=False)


def seal_packer() -> None:
    if _packer["p"] is None:
        return
    _packer["sealed"] = True
    _rebuild(seal=True)


def set_packer_query_time(timestamp_s: float) -> None:
    _packer["query_t"] = float(timestamp_s)


def causal_lookup_on() -> bool:
    return os.environ.get("UMIFT_V4_FIELD_CAUSAL", "").strip().lower() in ("1", "true", "yes", "on")


def causal_index_at(times, rgb, now: float) -> int:
    """Latest sample with time <= now-50 ms whose next RGB is already <= now.

    This is the index stored in v4_follow_frames_smooth.npz.
    """
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    rgb = np.asarray([] if rgb is None else rgb, dtype=np.float64).reshape(-1)
    if len(times) == 0 or len(rgb) < 2:
        return -1
    nxt = np.searchsorted(rgb, times, side="right")
    limit = float(now) - _PACK_AHEAD_S
    best = -1
    for i, sample_t in enumerate(times):
        if float(sample_t) > limit:
            break
        nxt_i = int(nxt[i])
        if nxt_i >= len(rgb) or float(rgb[nxt_i]) > float(now):
            continue
        best = i
    return best


def _lookup_follow(p_fix, R_tcp):
    if causal_lookup_on() and _packer["R_follow"] is not None and _packer["t"] is not None:
        now = _packer["query_t"]
        if now is None:
            now = float(_packer["t"][-1])
        index = causal_index_at(_packer["t"], _packer["rgb"], float(now))
        if index >= 0:
            return _packer["R_follow"][index]
        return _hold_near_foot(p_fix, R_tcp)
    if _packer["R_follow"] is not None and int(_packer["ready"]) > 0:
        times = _packer["t"]
        ready = int(_packer["ready"])
        query_t = _packer["query_t"]
        if query_t is None:
            return _packer["R_follow"][ready - 1]
        index = int(np.searchsorted(times[:ready], float(query_t)))
        index = min(max(index, 0), ready - 1)
        if index > 0 and abs(float(times[index]) - float(query_t)) > abs(float(times[index - 1]) - float(query_t)):
            index -= 1
        return _packer["R_follow"][index]
    return _hold_near_foot(p_fix, R_tcp)


def _hold_near_foot(p_fix, R_tcp):
    p_fix = np.asarray(p_fix, dtype=np.float64).reshape(3)
    free_R = np.asarray(_mold().query(p_fix)["R"], dtype=np.float64).reshape(3, 3)
    foot = _mold().project(p_fix[None])[0]
    prev = _packer["foot"]
    if prev is None:
        _packer["foot"] = {"p": p_fix.copy(), "x": foot.copy(), "R": free_R.copy()}
        return free_R
    jump = float(np.linalg.norm(foot - prev["x"]))
    allowed = float(np.linalg.norm(p_fix - prev["p"])) + _JUMP_REJECT_M
    if jump > allowed:
        return prev["R"]
    prev["p"] = p_fix.copy()
    prev["x"] = foot.copy()
    prev["R"] = free_R.copy()
    return free_R


def _follow_in_base(SE3_base: np.ndarray) -> np.ndarray:
    from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from PyriteEnvSuites.env_runners.umift_env_runner import (
        pose7_batch_to_fixture,
        se3_batch_fixture_to_base,
    )

    T = load_workcell_extrinsics().T_fixture_from_right_base
    pose7 = Rp_to_pose7(SE3_base[:3, :3][None], SE3_base[:3, 3][None])
    R_fix, p_fix = pose7_to_Rp(pose7_batch_to_fixture(pose7, T))
    R_follow_fix = _lookup_follow(p_fix[0], R_fix[0])
    R_base, _p = se3_batch_fixture_to_base(
        np.asarray(R_follow_fix, dtype=np.float64).reshape(1, 3, 3),
        p_fix,
        T,
    )
    return R_base[0]


def packer_ready() -> int:
    return int(_packer["ready"])


def last_decode_rotation():
    """Follow rotation used by the last v4 decode, in the right-base frame."""
    if _last_decode_R is None:
        return None
    return np.array(_last_decode_R, copy=True)


def _follow_and_field_normal(query_xyz_base):
    """Follow z and the outward field normal at a right-base xyz."""
    if _last_decode_R is None:
        raise RuntimeError("v4 decode did not record a follow rotation; not sending")
    if int(_packer["ready"]) <= 0:
        raise RuntimeError(f"v4 follow is not ready (ready={_packer['ready']}); not sending")
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

    T = np.asarray(load_workcell_extrinsics().T_fixture_from_right_base, dtype=np.float64).reshape(4, 4)
    n_dec = T[:3, :3] @ np.asarray(_last_decode_R, dtype=np.float64).reshape(3, 3)[:, 2]
    nlen = float(np.linalg.norm(n_dec))
    if nlen < 1e-9:
        raise RuntimeError("v4 decode normal is zero; not sending")
    n_dec = n_dec / nlen
    p = np.asarray(query_xyz_base, dtype=np.float64).reshape(3)
    p_fix = T[:3, :3] @ p + T[:3, 3]
    query = _mold().query(p_fix.reshape(1, 3))
    n_field = np.asarray(query["R"], dtype=np.float64).reshape(3, 3)[:, 2]
    if getattr(_mold(), "orientation_z_inward", False):
        n_field = -n_field
    flen = float(np.linalg.norm(n_field))
    if flen < 1e-9:
        raise RuntimeError("field normal is zero; not sending")
    n_field = n_field / flen
    foot = np.asarray(query["x_s"], dtype=np.float64).reshape(3)
    return n_dec, n_field, foot, T


def field_normal_angle(query_xyz_base) -> float:
    """Degrees between the follow normal and the field normal at ``query_xyz_base``.

    Does not apply the limit. The runner asks once at the measured TCP and once
    at the ensembled nominal.
    """
    n_dec, n_field, _foot, _T = _follow_and_field_normal(query_xyz_base)
    dot = float(np.clip(np.dot(n_dec, n_field), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def assert_decode_matches_field(query_xyz_base, limit_deg=DECODE_FIELD_MAX_DEG) -> float:
    """Raise when the follow normal is more than ``limit_deg`` from the field at this point.

    The live runner passes the measured TCP. The ensembled nominal can sit on
    another face, so it is logged and not used for the limit. A ready count of
    0 also raises.
    """
    ang = field_normal_angle(query_xyz_base)
    if ang > float(limit_deg):
        raise RuntimeError(
            f"decode normal is {ang:.1f} deg from the field normal "
            f"(limit {float(limit_deg):.0f}); not sending"
        )
    return ang


def cap_virtual_target_depth(vt_pose7, tcp_xyz_base, max_depth_m):
    """Pull virtual-target xyz back to ``max_depth_m`` inside the TCP's face.

    Depth is positive into the mold along the outward normal at the measured
    TCP. An outside target is left alone. Rotation is unchanged. Returns
    ``(pose7, n_fired, max_raw_depth_m)``.
    """
    _n_dec, normal, foot, T = _follow_and_field_normal(tcp_xyz_base)
    T_inv = np.linalg.inv(T)
    vt = np.array(vt_pose7, dtype=np.float64, copy=True).reshape(-1, 7)
    n_fired = 0
    max_raw = 0.0
    for i in range(len(vt)):
        v_fix = T[:3, :3] @ vt[i, :3] + T[:3, 3]
        depth = -float(np.dot(v_fix - foot, normal))
        max_raw = max(max_raw, depth)
        if depth > float(max_depth_m):
            v_fix = v_fix + (depth - float(max_depth_m)) * normal
            vt[i, :3] = T_inv[:3, :3] @ v_fix + T_inv[:3, 3]
            n_fired += 1
    return vt, n_fired, max_raw


def cap_vt_depth_to_force(vt_pose7, foot_fix, normal_fix, T_fix_from_base, stiffness, max_force_n):
    """Limit each step's VT depth to ``F_max / k_press``.

    Depth is positive into the mold along ``normal_fix`` at ``foot_fix``.
    ``k_press`` is that step's commanded press-axis stiffness in N/m. An
    outside target is left alone. Rotation is unchanged. Returns
    ``(pose7, n_fired, max_raw_force_n)`` with force ``k * depth``.
    """
    vt = np.array(vt_pose7, dtype=np.float64, copy=True).reshape(-1, 7)
    T = np.asarray(T_fix_from_base, dtype=np.float64).reshape(4, 4)
    T_inv = np.linalg.inv(T)
    foot = np.asarray(foot_fix, dtype=np.float64).reshape(3)
    normal = np.asarray(normal_fix, dtype=np.float64).reshape(3)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    k = np.asarray(stiffness, dtype=np.float64).reshape(-1)
    n = min(len(vt), len(k))
    n_fired = 0
    max_raw = 0.0
    limit_n = float(max_force_n)
    for i in range(n):
        kk = float(k[i])
        if kk <= 1.0:
            continue
        v_fix = T[:3, :3] @ vt[i, :3] + T[:3, 3]
        depth = -float(np.dot(v_fix - foot, normal))
        force = kk * depth if depth > 0.0 else 0.0
        max_raw = max(max_raw, force)
        limit_m = limit_n / kk
        if depth > limit_m:
            v_fix = v_fix + (depth - limit_m) * normal
            vt[i, :3] = T_inv[:3, :3] @ v_fix + T_inv[:3, 3]
            n_fired += 1
    return vt, n_fired, max_raw


def cap_press_force(vt_pose7, tcp_xyz_base, stiffness, max_force_n):
    """Limit each step's VT depth at the measured TCP to ``F_max / k_press``."""
    _n_dec, normal, foot, T = _follow_and_field_normal(tcp_xyz_base)
    return cap_vt_depth_to_force(vt_pose7, foot, normal, T, stiffness, max_force_n)


def action21_postprocess_v4(action, current_SE3, id_list, fix_orientation=False):
    global _last_decode_R
    if not enabled():
        _last_decode_R = None
        if _STOCK is None:
            raise RuntimeError("v4 stock postprocess was not bound; not sending")
        return _STOCK(action, current_SE3, id_list, fix_orientation)
    arm = int(id_list[0])
    SE3 = np.asarray(current_SE3[arm], dtype=np.float64).reshape(4, 4)
    R = _follow_in_base(SE3)
    _last_decode_R = np.array(R, copy=True)
    return to_global(action, current_SE3, id_list, R, fix_orientation)


def install_postprocess():
    """Point the type-conversion module at the v4 postprocess. Call before the controller is built."""
    global _STOCK
    import PyriteConfig.tasks.umift.umift_type_conversions as conversions

    if _STOCK is None:
        _STOCK = conversions.action21_postprocess
    bind_stock(_STOCK)
    conversions.action21_postprocess = action21_postprocess_v4
    return action21_postprocess_v4
