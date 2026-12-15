"""Runner-side rate-limited follow for r1rel-local.

Training does not import this module. It reads ``mold_R_follow_0`` through
``r1rel_local_convert``. ``field_v2`` and ``fixb_field`` are imported only
when a comparison hold or a live field query actually runs.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from PyriteConfig.tasks.umift.umift_type_conversions import action21_postprocess
from surface.datasets.r1rel_local_convert import (  # noqa: F401
    action_local,
    local_action,
    obs_local,
    rebase_eef_pos,
    reset_query_carry,
    robot_index_at_rgb,
    same_rotation,
    set_query_carry,
    to_global,
)

_STOCK_POSTPROCESS = action21_postprocess
# 180 deg/s is the ablation. Unset UMIFT_FOLLOW_OMEGA_DEG_S uses the sign rule.
FOLLOW_OMEGA_DEG_S = 180.0
# A shorter step is hold-the-past-sign, not a vote. Episode start is below this.
SIGN_MOTION_M = 0.005
_TANGENT_FLIP = np.diag([-1.0, -1.0, 1.0])
_smooth_table = None


def step_carry(prev_carry, prev_tool, field, tool):
    """One step of ``carry_frames``. Holds the previous frame on a field jump the tool did not make."""
    from surface.field.field_v2 import carry_frames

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


def follow_omega_deg_s():
    """Ablation rate, or None for the causal sign rule. Unset and null are None."""
    raw = os.environ.get("UMIFT_FOLLOW_OMEGA_DEG_S", "").strip().lower()
    if raw in ("", "none", "null"):
        return None
    return float(raw)


def sign_frames_and_anchors(
    frames, feet, prev_frame=None, prev_foot=None, prev_anchor=None
):
    """Sign from an anchor foot, plus the anchor in effect after each sample.

    The anchor moves only when ``|feet[i] - anchor| >= SIGN_MOTION_M``. Between
    decisions the previous output's sign is held. Sample 0, with no previous
    foot, keeps the stored t1 and anchors at ``feet[0]``. ``propagate_t1`` is
    not used. ``prev_anchor`` is that anchor; it defaults to ``prev_foot``.
    """
    frames = np.asarray(frames, dtype=np.float64).reshape(-1, 3, 3)
    feet = np.asarray(feet, dtype=np.float64).reshape(-1, 3)
    if len(frames) != len(feet):
        raise RuntimeError(f"frames {len(frames)} != feet {len(feet)}")
    out = np.empty_like(frames)
    anchors = np.empty_like(feet)
    if len(frames) == 0:
        return out, anchors
    if prev_frame is None:
        out[0] = frames[0]
        anchors[0] = feet[0]
        start = 1
        prev_t1 = np.array(frames[0, :, 0], copy=True)
        anchor = np.array(feet[0], copy=True)
    else:
        if prev_foot is None and prev_anchor is None:
            raise RuntimeError("prev_anchor or prev_foot is required with prev_frame")
        start = 0
        prev_t1 = np.asarray(prev_frame, dtype=np.float64).reshape(3, 3)[:, 0].copy()
        anchor = np.array(prev_foot if prev_anchor is None else prev_anchor, dtype=np.float64, copy=True)
    for i in range(start, len(frames)):
        rotation = frames[i]
        delta = feet[i] - anchor
        if float(np.linalg.norm(delta)) >= SIGN_MOTION_M:
            if float(np.dot(rotation[:, 0], delta)) < 0.0:
                rotation = tangent_flip(rotation)
            anchor = np.array(feet[i], copy=True)
        elif float(np.dot(rotation[:, 0], prev_t1)) < 0.0:
            rotation = tangent_flip(rotation)
        out[i] = rotation
        anchors[i] = anchor
        prev_t1 = rotation[:, 0].copy()
    return out, anchors


def causal_sign_frames(frames, feet, prev_frame=None, prev_foot=None, prev_anchor=None) -> np.ndarray:
    """``sign_frames_and_anchors`` frames only."""
    out, _anchors = sign_frames_and_anchors(
        frames, feet, prev_frame=prev_frame, prev_foot=prev_foot, prev_anchor=prev_anchor
    )
    return out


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
_last_decode_R = None
# 5845's logged decode-vs-clamp angle has median 15.5°. 60° covers that,
# a 10° p95 lag, and the 49° jump, and still rejects a TCP-frame decode (~135°).
DECODE_CLAMP_MAX_DEG = 60.0


def reset_online_carry() -> None:
    global _last_decode_R
    _online["R_carry"] = None
    _online["t"] = None
    _last_decode_R = None
    _packer["p"] = None
    _packer["R_tcp"] = None
    _packer["t"] = None
    _packer["rgb"] = None
    _packer["R_field"] = None
    _packer["feet"] = None
    _packer["R_follow"] = None
    _packer["ready"] = 0
    _packer["foot"] = None
    _packer["sealed"] = False
    _packer["query_t"] = None
    _packer["committed_R"] = None
    _packer["committed_foot"] = None
    _packer["follow_jump_rejected"] = 0
    _packer["follow_jump_deg"] = 0.0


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


# Pack-time foot, from fixb_labels_tracked.tracked_project before commit 2d98129.
# Centered 0.1 s Savitzky-Golay, closest point, then repair an RGB interval whose
# foot step exceeds the TCP step by more than 15 mm. The current tracked_project
# calls track_foot instead, and that does not reproduce mold_R_field_0.
_PACK_WINDOW_S = 0.1
_PACK_HOP_M = 0.015
_PACK_AHEAD_S = 0.05
_JUMP_REJECT_M = 0.010
_packer = {
    "p": None,
    "R_tcp": None,
    "t": None,
    "rgb": None,
    "R_field": None,
    "feet": None,
    "R_follow": None,
    "anchor": None,
    "ready": 0,
    "foot": None,
    "sealed": False,
    "committed_R": None,
    "committed_foot": None,
    "follow_jump_rejected": 0,
    "follow_jump_deg": 0.0,
}


def _packer_field_frames(position, timestamps, rgb_times):
    """Field frames written into ``mold_R_field_0`` by the October odom relabel.

    ``position`` is the fixture TCP. The smooth is the centered 0.1 s
    Savitzky-Golay. The foot is the closest point on the Poisson field mesh.
    An RGB interval whose foot moves more than 15 mm farther than the TCP is
    walked from the previous foot and reprojected.
    """
    from scipy.signal import savgol_filter

    position = np.asarray(position, dtype=np.float64).reshape(-1, 3)
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if len(position) != len(timestamps):
        raise RuntimeError(f"tcp {len(position)} != times {len(timestamps)}")
    if len(position) == 0:
        return np.zeros((0, 3, 3)), np.zeros((0, 3))
    if len(position) < 2:
        foot = _project_points(position)
        return _field_query(position[0])[None], foot
    dt = float(np.median(np.diff(timestamps)))
    win = max(5, int(round(_PACK_WINDOW_S / max(dt, 1e-6))) | 1)
    smoothed = position.copy() if len(position) <= win else savgol_filter(position, win, 2, axis=0)
    foot = _project_points(smoothed)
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
                foot[i] = _project_points((foot[i - 1] + (smoothed[i] - smoothed[i - 1]))[None])[0]
    return _frames_at_feet(foot), foot


def packer_field_frames(position, timestamps, rgb_times):
    frames, _foot = _packer_field_frames(position, timestamps, rgb_times)
    return frames


def _project_points(position):
    return _mold_field().project(np.asarray(position, dtype=np.float64).reshape(-1, 3))


def _frames_at_feet(foot):
    return np.asarray(_mold_field().query(foot)["R"], dtype=np.float64).reshape(-1, 3, 3)


def _field_path() -> str:
    return (
        os.environ.get("UMIFT_R1REL_LOCAL_FIELD", "").strip()
        or os.environ.get("UMIFT_MOLD_FIELD", "").strip()
        or (
            "/mnt/data/umidata/ft/mold_aware_datasets/"
            "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz"
        )
    )


def _smooth_frames_table():
    global _smooth_table
    if _smooth_table is None:
        path = Path(_field_path()).with_name("fixb_smooth_frames.npz")
        table = np.load(path)["frames"]
        if len(table) != len(_mold_field().vertices):
            raise RuntimeError(f"{path} has {len(table)} frames, field has {len(_mold_field().vertices)}")
        _smooth_table = table
    return _smooth_table


def smooth_frames_at(feet) -> np.ndarray:
    """Barycentric frames from the smooth sidecar. Vertex signs agree inside the triangle."""
    from surface.field.fixb_field import orthonormal_frames

    feet = np.asarray(feet, dtype=np.float64).reshape(-1, 3)
    table = _smooth_frames_table()
    _x, vid, w = _mold_field().closest(feet)
    t1 = np.asarray(table[vid, :, 0], dtype=np.float64)
    normal = np.asarray(table[vid, :, 2], dtype=np.float64)
    ref = t1[np.arange(len(t1)), np.argmax(w, axis=1)]
    dots = np.einsum("nvc,nc->nv", t1, ref)
    t1 = np.where(dots[..., None] < 0.0, -t1, t1)
    blended_t1 = np.einsum("nv,nvc->nc", w, t1)
    blended_n = np.einsum("nv,nvc->nc", w, normal)
    return orthonormal_frames(blended_t1, blended_n)


def choose_follow(position, timestamps, rgb_times, seed, omega_deg_s):
    """Shared by the zarr build and the live packer.

    ``omega_deg_s is None`` is the smooth field plus the anchor sign rule.
    A number is the 180 deg/s ablation on the raw field frames.
    Returns ``(follow, raw_frames, feet, anchors)``. ``anchors`` is None for the ablation.
    """
    frames, feet = _packer_field_frames(position, timestamps, rgb_times)
    anchors = None
    if omega_deg_s is None:
        follow, anchors = sign_frames_and_anchors(smooth_frames_at(feet), feet)
    else:
        follow = follow_frames(frames, timestamps, seed, float(omega_deg_s))
    return follow, frames, feet, anchors


def _mold_field():
    global _field
    if _field is None:
        _field_query(np.zeros(3))
    return _field


def _ready_count(times, rgb, sealed):
    """Samples whose centered window and next image are already in the buffer."""
    count = len(times)
    if sealed or count == 0:
        return count
    rgb = np.asarray([] if rgb is None else rgb, dtype=np.float64).reshape(-1)
    if len(rgb) < 2:
        return 0
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    last = float(times[-1]) - _PACK_AHEAD_S
    past = np.flatnonzero(times > last)
    if len(past):
        count = int(past[0])
    if count == 0:
        return 0
    missing = np.flatnonzero(np.searchsorted(rgb, times[:count], side="right") >= len(rgb))
    if len(missing):
        return int(missing[0])
    return count


def packer_incremental_enabled() -> bool:
    """UMIFT_PACKER_INCREMENTAL=1 keeps the frozen prefix and rebuilds the tail."""
    return os.environ.get("UMIFT_PACKER_INCREMENTAL", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# Savitzky-Golay is centered, and hop repair walks one RGB interval. Frames older
# than this before the previous end stay put. The slice starts further back so
# the kept samples see the same window a full rebuild would.
_PACK_TAIL_KEEP_S = 0.08
_PACK_TAIL_SLICE_S = 0.30
_packer_incremental_announced = False


def ingest_base_poses(pose7_base, robot_times, rgb_times) -> None:
    """Append right-base TCP and rebuild the packer frames on the prefix seen so far."""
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
    _rebuild_packer(seal=False)


def seal_packer() -> None:
    """The recording has ended, so the centered window at the tail is final."""
    if _packer["p"] is None:
        return
    _packer["sealed"] = True
    _rebuild_packer(seal=True)


def hold_field_jumps(frames, feet, max_step_deg=10.0, max_hop_m=_PACK_HOP_M):
    """Repeat the previous field frame when one sample spins or the foot hops."""
    state = {}
    out = np.empty_like(frames)
    flags = np.zeros(len(frames), dtype=np.uint8)
    degs = np.zeros(len(frames), dtype=np.float64)
    for i in range(len(frames)):
        out[i] = commit_follow(frames[i], feet[i], state, max_step_deg, max_hop_m)
        flags[i] = state["rejected"]
        degs[i] = state["deg"]
    return out, flags, degs


def _store_packer(frames, feet, follow, times, seal: bool, anchors=None) -> None:
    _packer["R_field"] = frames
    _packer["feet"] = feet
    _packer["R_follow"] = follow
    _packer["anchor"] = anchors
    _packer["ready"] = _ready_count(times, _packer["rgb"], seal or _packer["sealed"])


def _rebuild_packer_full(times, seal: bool) -> None:
    follow, frames, feet, anchors = choose_follow(
        _packer["p"], times, _packer["rgb"], _packer["R_tcp"][0], follow_omega_deg_s()
    )
    _store_packer(frames, feet, follow, times, seal, anchors)


def _rebuild_packer_tail(times, seal: bool) -> None:
    """Recompute field frames and the follow integral on the newest slice only.

    ``follow_frames`` is a causal loop from the first TCP, so a full rebuild is
    linear in the episode. The prefix follow is already that integral. The
    centered smooth and the hop repair only revise the last window.
    """
    global _packer_incremental_announced
    prev = _packer["R_follow"]
    prev_n = len(prev)
    anchor = float(times[min(prev_n, len(times)) - 1])
    start = int(np.searchsorted(times, anchor - _PACK_TAIL_SLICE_S))
    replace = int(np.searchsorted(times, anchor - _PACK_TAIL_KEEP_S))
    replace = max(replace, start + 1)
    replace = min(replace, prev_n)
    if start >= len(times) - 2 or replace < 1 or replace >= len(times):
        _rebuild_packer_full(times, seal)
        return
    if not _packer_incremental_announced:
        print("[packer] incremental tail rebuild on", flush=True)
        _packer_incremental_announced = True
    frames_s, feet_s = _packer_field_frames(_packer["p"][start:], times[start:], _packer["rgb"])
    rel = replace - start
    frames = np.concatenate([_packer["R_field"][:replace], frames_s[rel:]], axis=0)
    feet = np.concatenate([_packer["feet"][:replace], feet_s[rel:]], axis=0)
    omega = follow_omega_deg_s()
    prev_anchors = _packer["anchor"]
    if omega is None and (prev_anchors is None or len(prev_anchors) < replace):
        _rebuild_packer_full(times, seal)
        return
    if omega is None:
        tail, tail_anchor = sign_frames_and_anchors(
            smooth_frames_at(feet_s[rel:]),
            feet_s[rel:],
            prev_frame=prev[replace - 1],
            prev_anchor=prev_anchors[replace - 1],
        )
        follow = np.concatenate([prev[:replace], tail], axis=0)
        anchors = np.concatenate([prev_anchors[:replace], tail_anchor], axis=0)
        _store_packer(frames, feet, follow, times, seal, anchors)
        return
    else:
        tail = follow_frames(
            frames[replace - 1 :],
            times[replace - 1 :],
            prev[replace - 1],
            omega,
        )
        follow = np.concatenate([prev[:replace], tail[1:]], axis=0)
    _store_packer(frames, feet, follow, times, seal)


def _rebuild_packer(seal: bool) -> None:
    times = _packer["t"]
    prev = _packer["R_follow"]
    long_enough = (
        prev is not None
        and len(prev) > 50
        and float(times[-1] - times[0]) > _PACK_TAIL_SLICE_S + 0.05
    )
    if packer_incremental_enabled() and long_enough:
        _rebuild_packer_tail(times, seal)
        return
    _rebuild_packer_full(times, seal)


def set_packer_query_time(timestamp_s: float) -> None:
    """Robot time of the TCP about to be decoded. The follow is the packer frame at that time."""
    _packer["query_t"] = float(timestamp_s)


def _geodesic_deg(a, b) -> float:
    rel = np.asarray(a, dtype=np.float64).T @ np.asarray(b, dtype=np.float64)
    c = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def follow_jump_guard_on() -> bool:
    return os.environ.get("UMIFT_FOLLOW_JUMP_GUARD", "").strip().lower() in ("1", "true", "yes", "on")


def follow_seed_tcp_on() -> bool:
    """Not-ready lookups use the TCP-seeded follow. Off refuses to send."""
    return os.environ.get("UMIFT_FOLLOW_SEED_TCP", "").strip().lower() in ("1", "true", "yes", "on")


def follow_max_step_deg() -> float:
    return float(os.environ.get("UMIFT_FOLLOW_MAX_STEP_DEG", "10"))


def commit_follow(candidate_R, candidate_foot, state, max_step_deg=10.0, max_hop_m=_PACK_HOP_M):
    """Keep the previous frame when this one spins or the foot hops.

    Returns the frame to use. ``state`` gains rejected=1 and deg=the raw angle
    when the candidate is dropped. The first frame is always kept.
    """
    prev_R = state.get("R")
    prev_x = state.get("foot")
    ang = 0.0 if prev_R is None else _geodesic_deg(prev_R, candidate_R)
    hop = 0.0 if prev_x is None else float(np.linalg.norm(np.asarray(candidate_foot) - prev_x))
    if prev_R is not None and (ang > float(max_step_deg) or hop > float(max_hop_m)):
        state["rejected"] = 1
        state["deg"] = ang
        return prev_R
    state["R"] = np.array(candidate_R, copy=True)
    state["foot"] = None if candidate_foot is None else np.array(candidate_foot, copy=True)
    state["rejected"] = 0
    state["deg"] = ang
    return state["R"]


def follow_jump_report():
    """(rejected, raw angle deg) from the last lookup. Zero when the guard is off."""
    return int(_packer.get("follow_jump_rejected") or 0), float(_packer.get("follow_jump_deg") or 0.0)


def _commit_lookup(R, foot):
    state = {
        "R": _packer["committed_R"],
        "foot": _packer["committed_foot"],
    }
    out = commit_follow(R, foot, state, follow_max_step_deg(), _PACK_HOP_M)
    _packer["committed_R"] = state.get("R")
    _packer["committed_foot"] = state.get("foot")
    return out, int(state.get("rejected") or 0), float(state.get("deg") or 0.0)


def _guard_follow_to(index):
    """One commit per lookup. A sample-to-sample cap never fires: the follow is rate limited."""
    candidate = _packer["R_follow"][index]
    if not follow_jump_guard_on():
        return candidate
    foot = None if _packer["feet"] is None else _packer["feet"][index]
    kept, flag, deg = _commit_lookup(candidate, foot)
    _packer["follow_jump_rejected"] = flag
    _packer["follow_jump_deg"] = deg
    if flag:
        print(f"[follow-jump] rejected angle {deg:.1f} deg max {follow_max_step_deg():.1f}")
    return kept


def _lookup_follow(p_fix, R_tcp):
    """Packer follow at the query time. A packer that is not ready does not decode.

    5845's live ring buffer is ready on the first query (about 8 s of pose
    history, ready count in the thousands). There is no TCP or raw-field fallback.
    """
    if _packer["R_follow"] is None or int(_packer["ready"]) <= 0:
        if not follow_seed_tcp_on():
            raise RuntimeError(
                "r1rel_local follow frame is not ready "
                f"(ready={int(_packer['ready'])}); refusing to send"
            )
        frames = _packer["R_follow"]
        if frames is None or len(frames) == 0:
            return np.asarray(R_tcp, dtype=np.float64).reshape(3, 3)
        times = _packer["t"]
        n = len(frames)
        query_t = _packer["query_t"]
        if query_t is None:
            index = n - 1
        else:
            index = int(np.searchsorted(times[:n], float(query_t)))
            index = min(max(index, 0), n - 1)
            if index > 0 and abs(float(times[index]) - float(query_t)) > abs(
                float(times[index - 1]) - float(query_t)
            ):
                index -= 1
        return _guard_follow_to(index)
    del p_fix, R_tcp
    times = _packer["t"]
    ready = int(_packer["ready"])
    query_t = _packer["query_t"]
    if query_t is None:
        index = ready - 1
    else:
        index = int(np.searchsorted(times[:ready], float(query_t)))
        index = min(max(index, 0), ready - 1)
        if index > 0 and abs(float(times[index]) - float(query_t)) > abs(float(times[index - 1]) - float(query_t)):
            index -= 1
    return _guard_follow_to(index)


def _hold_near_foot(p_fix, R_tcp):
    """Reject a closest-point foot that jumps more than 10 mm past the tool step."""
    p_fix = np.asarray(p_fix, dtype=np.float64).reshape(3)
    free_R = _field_query(p_fix)
    foot = _project_points(p_fix[None])[0]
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


def _field_query(p):
    global _field
    if _field is None:
        from pathlib import Path

        from surface.field.fixb_field import FixBMoldField

        path = (
            os.environ.get("UMIFT_R1REL_LOCAL_FIELD", "").strip()
            or os.environ.get("UMIFT_MOLD_FIELD", "").strip()
            or (
                "/mnt/data/umidata/ft/mold_aware_datasets/"
                "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz"
            )
        )
        _field = FixBMoldField(Path(path))
    geom = _field.query(np.asarray(p, dtype=np.float64).reshape(3))
    return np.asarray(geom["R"], dtype=np.float64).reshape(3, 3)


def _follow_in_base(SE3_base: np.ndarray) -> np.ndarray:
    """Follow the field in the fixture frame, then return that rotation in right-base.

    Uses the same ``pose7_batch_to_fixture`` / ``se3_batch_fixture_to_base`` pair
    as the mold-geom fill. The live TCP arrives in right-base.
    """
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


def last_decode_rotation():
    """Follow rotation used by the last local decode, in the right-base frame."""
    if _last_decode_R is None:
        return None
    return np.array(_last_decode_R, copy=True)


def clamp_inward_normal(field, p_fix) -> np.ndarray:
    """Unit inward normal at ``p_fix``. One point or a batch.

    A raw field stores the outward normal in column 2. A field with
    ``orientation_z_inward`` already stores the inward column, so it is not
    flipped again. Both return the same direction.
    """
    p = np.asarray(p_fix, dtype=np.float64)
    single = p.ndim == 1
    frames = np.asarray(field.query(p.reshape(-1, 3))["R"], dtype=np.float64).reshape(-1, 3, 3)
    normal = np.array(frames[:, :, 2], copy=True)
    if not getattr(field, "orientation_z_inward", False):
        normal = -normal
    length = np.linalg.norm(normal, axis=1)
    if np.any(length < 1e-9):
        raise RuntimeError("clamp normal is zero; not sending")
    normal = normal / length[:, None]
    return normal[0] if single else normal


def assert_decode_matches_clamp(
    R_base,
    nominal_xyz_base,
    T_fixture_from_base,
    n_clamp_fixture=None,
    limit_deg=DECODE_CLAMP_MAX_DEG,
) -> float:
    """Raise when the decode normal and the inward clamp normal differ by more than the limit.

    ``n_clamp_fixture`` is that inward normal. Callers use ``clamp_inward_normal``.
    When it is omitted, the packer field supplies it through the same helper.
    """
    T = np.asarray(T_fixture_from_base, dtype=np.float64).reshape(4, 4)
    n_dec = T[:3, :3] @ np.asarray(R_base, dtype=np.float64).reshape(3, 3)[:, 2]
    nlen = float(np.linalg.norm(n_dec))
    if nlen < 1e-9:
        raise RuntimeError("r1rel_local decode normal is zero; not sending")
    n_dec = n_dec / nlen
    if n_clamp_fixture is None:
        p = np.asarray(nominal_xyz_base, dtype=np.float64).reshape(3)
        p_fix = T[:3, :3] @ p + T[:3, 3]
        n_clamp = clamp_inward_normal(_mold_field(), p_fix)
    else:
        n_clamp = np.asarray(n_clamp_fixture, dtype=np.float64).reshape(3)
    clen = float(np.linalg.norm(n_clamp))
    if clen < 1e-9:
        raise RuntimeError("clamp normal is zero; not sending")
    n_clamp = n_clamp / clen
    dot = float(np.clip(np.dot(n_dec, n_clamp), -1.0, 1.0))
    ang = float(np.degrees(np.arccos(dot)))
    if ang > float(limit_deg):
        raise RuntimeError(
            f"decode normal is {ang:.1f} deg from the clamp normal "
            f"(limit {float(limit_deg):.0f}); not sending"
        )
    return ang


def action21_postprocess_local(action, current_SE3, id_list, fix_orientation=False):
    """Drop-in postprocess. Flag off is the stock function. Flag on uses the follow frame.

    The field query and the follow run in the fixture frame. ``to_global`` still
    sees the right-base TCP, so the follow rotation is mapped back first.
    A follow frame that is not ready raises and does not decode.
    """
    global _last_decode_R
    if os.environ.get("UMIFT_R1REL_LOCAL") != "1":
        _last_decode_R = None
        return _STOCK_POSTPROCESS(action, current_SE3, id_list, fix_orientation)
    arm = int(id_list[0])
    SE3 = np.asarray(current_SE3[arm], dtype=np.float64).reshape(4, 4)
    R = _follow_in_base(SE3)
    _last_decode_R = np.array(R, copy=True)
    return to_global(action, current_SE3, id_list, R, fix_orientation)


def install_postprocess():
    """Point the type-conversion module at the local postprocess. Call before the controller is built."""
    import PyriteConfig.tasks.umift.umift_type_conversions as conversions

    conversions.action21_postprocess = action21_postprocess_local
    return action21_postprocess_local
