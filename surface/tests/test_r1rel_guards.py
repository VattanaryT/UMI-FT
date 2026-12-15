"""r1rel reuses the wrench hold and the TCP penetration check."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from surface.backends.hardware.mold_aware_runtime import MoldAwareRuntime, SafetyLimits
from surface.backends.hardware.r1rel_guards import apply, update

RUNNER = (
    Path(__file__).resolve().parents[2]
    / "PyriteEnvSuites"
    / "env_runners"
    / "umift_env_runner.py"
)


def _runtime():
    runtime = MoldAwareRuntime(
        field=None,
        R_off=np.eye(3),
        run_type="r1_world_world",
        limits=SafetyLimits(),
        dry_run=False,
    )
    apply(runtime, {})
    return runtime


def test_over_cap_holds_then_aborts():
    runtime = _runtime()
    cap = runtime.limits.max_force_n
    assert runtime.limits.wrench_hold_n == cap
    assert update(runtime, np.array([0.0]), cap - 1.0) == "ok"
    assert update(runtime, np.array([0.0]), cap) == "hold"
    assert update(runtime, np.array([0.0]), cap) == "abort"
    assert "wrench_abort" in runtime.last_hard_triggers


def test_penetration_over_the_limit_aborts():
    runtime = _runtime()
    limit = runtime.limits.max_tcp_penetration_m
    assert update(runtime, np.array([-limit - 0.001]), 0.0) == "abort"
    assert runtime.last_hard_triggers == ["tcp_penetration"]


def test_below_the_limits_changes_nothing():
    runtime = _runtime()
    sd = np.array([-runtime.limits.max_tcp_penetration_m + 0.001])
    before = sd.copy()
    assert update(runtime, sd, runtime.limits.max_force_n - 1.0) == "ok"
    assert runtime.last_triggers == []
    assert runtime.last_hard_triggers == []
    np.testing.assert_array_equal(sd, before)


def test_flags_default_on_and_config_can_disable():
    runtime = _runtime()
    assert runtime.limits.enable_wrench_hold is True
    assert runtime.limits.enable_tcp_penetration_abort is True
    assert runtime.limits.max_force_n == 120.0
    assert runtime.limits.max_tcp_penetration_m == 0.035
    off = MoldAwareRuntime(
        field=None,
        R_off=np.eye(3),
        run_type="r1_world_world",
        limits=SafetyLimits(),
        dry_run=False,
    )
    apply(
        off,
        {
            "r1rel_wrench_hold": False,
            "r1rel_tcp_penetration": False,
            "r1rel_max_force_n": 50.0,
        },
    )
    assert off.limits.max_force_n == 50.0
    assert off.limits.wrench_hold_n == 50.0
    assert update(off, np.array([-1.0]), 80.0) == "ok"
    text = RUNNER.read_text()
    assert "apply_r1rel_guards" in text
    assert "r1rel_guard_update" in text
