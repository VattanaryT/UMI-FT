"""Accumulated t2 clamp. Per-step lateral stays off unless set."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.backends.hardware.mold_aware_runtime import (  # noqa: E402
    _accum_state,
    clamp_command_xyz,
    reset_lateral_accum,
)


class _Plane:
    orientation_z_inward = False

    def project(self, p):
        out = np.asarray(p, dtype=np.float64).reshape(-1, 3).copy()
        out[:, 2] = 0.0
        return out

    def query(self, p):
        pts = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        foot = self.project(pts)
        frames = np.tile(np.eye(3), (len(pts), 1, 1))
        return {"x_s": foot, "R": frames}


class _Runtime:
    field = _Plane()

    def _outward_normal(self, rotation):
        return np.asarray(rotation, dtype=np.float64)[..., 2]


@pytest.fixture(autouse=True)
def _restore_clamp_env():
    saved = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(saved)
    reset_lateral_accum()


def _fresh(monkey_env):
    for key, value in monkey_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    reset_lateral_accum()
    _accum_state["loaded"] = False
    _accum_state["tree"] = None
    _accum_state["center"] = None


def test_accum_removes_only_excess_t2(tmp_path):
    center = np.zeros((5, 3), dtype=np.float64)
    center[:, 0] = np.linspace(0.0, 0.2, 5)
    path = tmp_path / "center.npz"
    np.savez(path, center_xyz=center)
    _fresh(
        {
            "UMIFT_VT_LATERAL_MODE": "accum",
            "UMIFT_VT_MAX_LATERAL_ACCUM_MM": "4",
            "UMIFT_VT_MAX_DEPTH_MM": "10",
            "UMIFT_VT_MAX_LATERAL_MM": None,
            "UMIFT_VT_DEMO_PATH": str(path),
        }
    )
    # Foot is 10 mm along +Y (t2). Nominal and VT keep a 30 mm t2 offset and an X offset.
    nominal = np.array([[0.10, 0.04, 0.01]])
    vt = np.array([[0.15, 0.07, 0.01]])
    measured = np.array([0.10, 0.010, 0.02, 1.0, 0.0, 0.0, 0.0])
    nom, out, report = clamp_command_xyz(_Runtime(), nominal, vt, np.eye(4), measured, now_s=0.0)
    np.testing.assert_allclose(nom, [[0.10, 0.034, 0.01]], atol=1e-9)
    np.testing.assert_allclose(out, [[0.15, 0.064, 0.01]], atol=1e-9)
    np.testing.assert_allclose(out - nom, vt - nominal, atol=1e-9)
    assert report["vt_accum_fired"][0] == 1
    np.testing.assert_allclose(report["vt_accum_drift_m"], [0.010])
    np.testing.assert_allclose(report["vt_accum_excess_m"], [0.006])
    # Per-step cap is off, so the tangential VT−nominal offset is not scaled.
    np.testing.assert_allclose(
        report["vt_lateral_clamped_m"], report["vt_lateral_raw_m"], atol=1e-9
    )


def test_accum_still_caps_depth(tmp_path):
    center = np.zeros((1, 3), dtype=np.float64)
    path = tmp_path / "center.npz"
    np.savez(path, center_xyz=center)
    _fresh(
        {
            "UMIFT_VT_LATERAL_MODE": "accum",
            "UMIFT_VT_MAX_LATERAL_ACCUM_MM": "4",
            "UMIFT_VT_MAX_DEPTH_MM": "10",
            "UMIFT_VT_MAX_LATERAL_MM": None,
            "UMIFT_VT_DEMO_PATH": str(path),
        }
    )
    nominal = np.array([[0.0, 0.0, 0.02]])
    vt = np.array([[0.0, 0.0, -0.05]])
    measured = np.array([0.0, 0.0, 0.02, 1.0, 0.0, 0.0, 0.0])
    _nom, out, report = clamp_command_xyz(_Runtime(), nominal, vt, np.eye(4), measured, now_s=0.0)
    np.testing.assert_allclose(out, [[0.0, 0.0, -0.01]], atol=1e-9)
    assert report["vt_clamp_fired"][0] == 1
    assert report["vt_accum_fired"][0] == 0


def test_lowpass_tracks_slow_drift():
    _fresh(
        {
            "UMIFT_VT_LATERAL_MODE": "accum",
            "UMIFT_VT_MAX_LATERAL_ACCUM_MM": "4",
            "UMIFT_VT_MAX_DEPTH_MM": "10",
            "UMIFT_VT_MAX_LATERAL_MM": None,
            "UMIFT_VT_DEMO_PATH": None,
        }
    )
    nominal = np.array([[0.0, 0.0, 0.01]])
    vt = np.array([[0.0, 0.0, 0.01]])
    drifts = []
    for i, y in enumerate((0.0, 0.0, 0.020)):
        measured = np.array([0.0, y, 0.02, 1.0, 0.0, 0.0, 0.0])
        _nom, _out, report = clamp_command_xyz(
            _Runtime(), nominal, vt, np.eye(4), measured, now_s=float(i)
        )
        drifts.append(float(report["vt_accum_drift_m"][0]))
    # First samples sit on the low-pass. The jump to 20 mm is past the 2 s mean.
    assert abs(drifts[0]) < 1e-9
    assert drifts[2] > 0.004
    assert report["vt_accum_fired"][0] == 1
