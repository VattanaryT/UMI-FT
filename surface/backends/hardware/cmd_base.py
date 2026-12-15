"""Decode-base switch for the r1rel executor.

``base_pose`` is ``measured`` or ``commanded``. The default is ``measured``.
Measured mode leaves the position origin in ``to_global`` as the measured TCP.
Commanded mode replaces only that origin. The follow frame is still looked up
at the measured TCP, and the stock orientation product still uses that TCP.

Shelved, not built: a converter ``label_base`` option, a dataset subclass, and
a task yaml. On stringer_v4 and stringer_v5_reviewed, ``ts_pose_command_0`` is
the same array as ``ts_pose_fb_0``, so relabeling training actions from the
stored command would not change a label. The live nominal target is the
previous chunk's absolute pose, sampled at the query time. Both modes write
that sample as ``ts_pose_cmd_live_0`` and the virtual target beside it.
Composing on the virtual target would add the press offset again each horizon.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

import numpy as np

LIVE_POSE_KEY = "ts_pose_cmd_live_0"
LIVE_VT_KEY = "ts_pose_vt_live_0"
LIVE_TIME_KEY = "ts_pose_cmd_live_time_stamps_0"
_ENV = "UMIFT_BASE_POSE"
_MODES = ("measured", "commanded")

_explicit: Optional[str] = None
_cmd_pose7: Optional[np.ndarray] = None
_vt_pose7: Optional[np.ndarray] = None
_cmd_times_s: Optional[np.ndarray] = None
_live_pose7: Optional[np.ndarray] = None
_live_vt: Optional[np.ndarray] = None
_live_time_s: Optional[float] = None


def parse_base_pose(value) -> str:
    """``None`` and ``""`` are ``measured``. Anything else must be a known mode."""
    if value is None:
        return "measured"
    text = str(value).strip().lower()
    if text in ("", "measured"):
        return "measured"
    if text == "commanded":
        return "commanded"
    raise ValueError(f"base_pose must be one of {_MODES}, got {value!r}")


def set_base_pose(value) -> str:
    """Override the env var for this process. ``measured`` is the default."""
    global _explicit
    _explicit = parse_base_pose(value)
    return _explicit


def base_pose(environ: Optional[Mapping[str, str]] = None) -> str:
    """Explicit ``set_base_pose`` wins. Otherwise ``UMIFT_BASE_POSE``, else measured."""
    if _explicit is not None and environ is None:
        return _explicit
    source = os.environ if environ is None else environ
    return parse_base_pose(source.get(_ENV))


def reset() -> None:
    """Clear the in-memory command. Does not unwrap a schedule tap already installed."""
    global _explicit, _cmd_pose7, _vt_pose7, _cmd_times_s, _live_pose7, _live_vt, _live_time_s
    _explicit = None
    _cmd_pose7 = None
    _vt_pose7 = None
    _cmd_times_s = None
    _live_pose7 = None
    _live_vt = None
    _live_time_s = None


def live_commanded_pose7() -> Optional[np.ndarray]:
    """Newest commanded TCP (7,), or None before any waypoint is scheduled."""
    if _live_pose7 is None:
        return None
    return np.array(_live_pose7, copy=True)


def _pose_rows(pose) -> np.ndarray:
    """Pose7 rows. A list is robot 0. ``7 x N`` is the scheduled layout; ``N x 7`` is kept."""
    if isinstance(pose, (list, tuple)):
        pose = pose[0]
    arr = np.asarray(pose, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise RuntimeError(f"pose must be 2d, got shape {arr.shape}")
    if arr.shape[-1] != 7 and arr.shape[0] in (7, 14):
        arr = arr[:7].T
    if arr.shape[-1] != 7:
        raise RuntimeError(f"pose shape {arr.shape} is not Nx7 or 7xN")
    rows = arr.reshape(-1, 7)
    if rows.shape[0] == 0:
        raise RuntimeError("pose chunk is empty")
    return np.array(rows, copy=True)


def _times_s(timestamps, count: int) -> np.ndarray:
    if timestamps is None:
        raise RuntimeError("commanded base schedule has no timestamps")
    times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if times.shape[0] != count:
        raise RuntimeError(f"waypoint count {count} does not match times {times.shape[0]}")
    # schedule_controls multiplies hardware seconds by 1000.
    if float(np.max(np.abs(times))) > 1.0e4:
        times = times / 1000.0
    return times


def note_chunk(nominal, virtual, timestamps) -> None:
    """Remember one sent chunk. The nominal pose is the next position origin."""
    global _cmd_pose7, _vt_pose7, _cmd_times_s
    nominal_rows = _pose_rows(nominal)
    times = _times_s(timestamps, nominal_rows.shape[0])
    virtual_rows = None if virtual is None else _pose_rows(virtual)
    if virtual_rows is not None and virtual_rows.shape[0] != nominal_rows.shape[0]:
        raise RuntimeError(
            f"nominal count {nominal_rows.shape[0]} does not match virtual {virtual_rows.shape[0]}"
        )
    order = np.argsort(times, kind="mergesort")
    _cmd_pose7 = nominal_rows[order]
    _vt_pose7 = None if virtual_rows is None else virtual_rows[order]
    _cmd_times_s = np.array(times[order], copy=True)


def note_sent_targets(nominal, virtual, timestamps) -> None:
    """Runner layout: nominal is per-arm ``N x 7`` or that list; virtual is scheduled ``7 x N``."""
    if isinstance(nominal, (list, tuple)):
        nominal = nominal[0]
    virtual = np.asarray(virtual, dtype=np.float64)
    if virtual.ndim == 2 and virtual.shape[0] in (7, 14):
        virtual = np.array(virtual[:7].T, copy=False)
    note_chunk(nominal, virtual, timestamps)


def note_schedule(pose7_cmd, timestamps) -> None:
    """Remember a nominal chunk. ``pose7_cmd`` here is that absolute target, not the virtual."""
    note_chunk(pose7_cmd, None, timestamps)


def _sample_rows(pose: np.ndarray, times: np.ndarray, now: float) -> np.ndarray:
    if pose.shape[0] == 1 or now <= float(times[0]):
        chosen = pose[0]
    elif now >= float(times[-1]):
        chosen = pose[-1]
    else:
        i = int(np.searchsorted(times, now, side="left"))
        if float(times[i]) == now or i == 0:
            chosen = pose[i]
        else:
            span = float(times[i] - times[i - 1])
            alpha = 0.0 if span <= 0.0 else (now - float(times[i - 1])) / span
            from PyriteUtility.spatial_math.spatial_utilities import pose7_interp

            chosen = pose7_interp(
                pose[i - 1], pose[i], np.asarray([alpha], dtype=np.float64)
            )[0]
    return np.asarray(chosen, dtype=np.float64).reshape(7).copy()


def sample_command(now_s: float) -> Optional[np.ndarray]:
    """Nominal pose7 the last chunk says the TCP reference is at ``now_s``."""
    global _live_pose7, _live_vt, _live_time_s
    if _cmd_pose7 is None or _cmd_times_s is None:
        _live_pose7 = None
        _live_vt = None
        _live_time_s = None
        return None
    now = float(now_s)
    _live_pose7 = _sample_rows(_cmd_pose7, _cmd_times_s, now)
    _live_vt = None if _vt_pose7 is None else _sample_rows(_vt_pose7, _cmd_times_s, now)
    _live_time_s = now
    return live_commanded_pose7()


def compose_translation(measured_p: np.ndarray) -> np.ndarray:
    """Position origin for ``to_global``.

    Measured mode, and commanded mode before any chunk, return
    ``measured_p`` itself. Commanded mode otherwise returns the live
    nominal xyz. The follow rotation is not touched.
    """
    if base_pose() != "commanded" or _live_pose7 is None:
        return measured_p
    return np.array(_live_pose7[:3], dtype=np.float64, copy=True)


def write_live_command(group) -> None:
    """Write the sampled command into one horizon group. No-op before the first schedule."""
    if _live_pose7 is None or _live_time_s is None:
        return
    group.create_dataset(LIVE_POSE_KEY, data=np.array(_live_pose7, dtype=np.float64, copy=True))
    if _live_vt is not None:
        group.create_dataset(LIVE_VT_KEY, data=np.array(_live_vt, dtype=np.float64, copy=True))
    group.create_dataset(
        LIVE_TIME_KEY, data=np.asarray([_live_time_s], dtype=np.float64)
    )


def on_query(env, controller, now_s: float) -> None:
    """Sample the previous nominal in both modes. Does not replace the postprocess."""
    del env, controller
    sample_command(float(now_s))
