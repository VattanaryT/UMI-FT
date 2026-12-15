"""Enable the existing wrench hold and TCP penetration checks on r1rel.

Both flags default on. The wrench cap is ``max_force_n`` from config.
``wrench_hold_update`` reads ``wrench_hold_n``, so that field is set from
``max_force_n`` here. The penetration check is ``note_tcp_penetration`` on the
signed distance ``fill_obs_raw`` already queried from the mold field.

The force cap default is 90 N. Penetration stays 35 mm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_MAX_FORCE_N = 90.0
DEFAULT_PENETRATION_M = 0.035
ABORT_LOG_NAME = "safety_aborts.jsonl"


def _flag(config, key: str) -> bool:
    if config is None or key not in config:
        return True
    return bool(config[key])


def _number(config, key: str, default: float) -> float:
    if config is None or key not in config or config[key] is None:
        return float(default)
    return float(config[key])


def apply(runtime, config=None) -> None:
    """Point the existing checks at the r1rel config. Flags default on."""
    limits = runtime.limits
    limits.enable_wrench_hold = _flag(config, "r1rel_wrench_hold")
    limits.enable_tcp_penetration_abort = _flag(config, "r1rel_tcp_penetration")
    limits.max_force_n = _number(config, "r1rel_max_force_n", DEFAULT_MAX_FORCE_N)
    limits.max_tcp_penetration_m = _number(
        config, "r1rel_max_tcp_penetration_m", DEFAULT_PENETRATION_M
    )
    limits.wrench_hold_n = float(limits.max_force_n)
    print(
        f"[r1rel][safety] wrench_hold={limits.enable_wrench_hold} "
        f"max_force_n={limits.max_force_n:.0f} "
        f"tcp_penetration={limits.enable_tcp_penetration_abort} "
        f"limit={limits.max_tcp_penetration_m * 1000:.0f} mm"
    )


def update(runtime, sd, force_n: float) -> str:
    """Run the existing penetration check, then the existing wrench hold.

    ``'abort'`` when the TCP is past the penetration limit. Otherwise the
    wrench-hold result: ``'ok'``, ``'hold'``, or ``'abort'``.
    """
    runtime.note_tcp_penetration(sd)
    if "tcp_penetration" in runtime.last_hard_triggers:
        return "abort"
    return runtime.wrench_hold_update(float(force_n))


def obs_force_n(obs_raw) -> float:
    """|F| of the newest wrench sample, or NaN when the obs has none."""
    if not obs_raw:
        return float("nan")
    for key in ("wrench_left_0", "wrench_0"):
        if key not in obs_raw:
            continue
        wrench = np.asarray(obs_raw[key], dtype=np.float64)
        if wrench.size == 0:
            continue
        return float(np.linalg.norm(wrench.reshape(-1, wrench.shape[-1])[-1, :3]))
    return float("nan")


def record_abort(episode_dir, triggers, force_n, time_s) -> None:
    """Append each abort trigger, force, and hardware time in the episode folder."""
    names = [triggers] if isinstance(triggers, str) else list(triggers)
    folder = Path(episode_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ABORT_LOG_NAME
    force = float(force_n)
    stamp = float(time_s)
    with path.open("a", encoding="utf-8") as handle:
        for name in names:
            handle.write(
                json.dumps(
                    {"trigger": str(name), "force_n": force, "time_s": stamp}
                )
                + "\n"
            )
