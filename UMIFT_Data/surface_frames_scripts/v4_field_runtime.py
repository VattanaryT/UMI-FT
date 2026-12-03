"""Live follow-frame decode for the v4 field policy.

Training reads the sealed follow npz. This module is the same packer, queried
from the right-base TCP the runner has. UMIFT_V4_FIELD=1 turns it on.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from v4_field_frames import (
    FOLLOW_OMEGA_DEG_S,
    follow_frames,
    packer_field_frames,
    to_global,
)

_STOCK = None
_field = None
_PACK_AHEAD_S = 0.05
_JUMP_REJECT_M = 0.010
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
        from fixb_field import FixBMoldField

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
    from fixb_labels import pose7_to_Rp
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
    from fixb_labels import Rp_to_pose7, pose7_to_Rp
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


def action21_postprocess_v4(action, current_SE3, id_list, fix_orientation=False):
    from PyriteConfig.tasks.umift.umift_type_conversions import action21_postprocess

    if not enabled():
        return action21_postprocess(action, current_SE3, id_list, fix_orientation)
    arm = int(id_list[0])
    SE3 = np.asarray(current_SE3[arm], dtype=np.float64).reshape(4, 4)
    return to_global(action, current_SE3, id_list, _follow_in_base(SE3), fix_orientation)


def install_postprocess():
    import PyriteConfig.tasks.umift.umift_type_conversions as conversions

    conversions.action21_postprocess = action21_postprocess_v4
    return action21_postprocess_v4
