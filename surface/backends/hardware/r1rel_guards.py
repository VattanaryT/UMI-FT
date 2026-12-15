"""Enable the existing wrench hold and TCP penetration checks on r1rel.

Both flags default on. The wrench cap is ``max_force_n`` from config.
``wrench_hold_update`` reads ``wrench_hold_n``, so that field is set from
``max_force_n`` here. The penetration check is ``note_tcp_penetration`` on the
signed distance ``fill_obs_raw`` already queried from the mold field.

Suggested from v4/v5 contact (|F| > 8 N), not yet picked:
wrench cap 120 N (v4 p99 is 114 N), penetration 35 mm (v4 into-mold p99 is 30 mm).
"""

from __future__ import annotations

DEFAULT_MAX_FORCE_N = 120.0
DEFAULT_PENETRATION_M = 0.035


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
