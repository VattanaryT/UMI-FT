"""Virtual-target clamp: depth past the surface, then tangential offset."""

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.backends.hardware.mold_aware_runtime import clamp_virtual_target_xyz, clamp_vt_positions  # noqa: E402


class _Plane:
    orientation_z_inward = False

    def query(self, p):
        pts = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        foot = pts.copy()
        foot[:, 2] = 0.0
        frames = np.tile(np.eye(3), (len(pts), 1, 1))
        return {"x_s": foot, "R": frames}


class _Runtime:
    field = _Plane()

    def _outward_normal(self, rotation):
        return np.asarray(rotation, dtype=np.float64)[..., 2]


def test_depth_then_lateral_on_a_plane():
    # Outward normal is +Z. 50 mm past the plane and 30 mm to the side.
    nominal = np.array([[0.0, 0.0, 0.02]])
    vt = np.array([[0.03, 0.0, -0.05]])
    foot = np.array([[0.0, 0.0, 0.0]])
    normal = np.array([[0.0, 0.0, 1.0]])
    out, report = clamp_vt_positions(nominal, vt, foot, normal, 0.010, 0.010)
    np.testing.assert_allclose(out, [[0.01, 0.0, -0.01]], atol=1e-9)
    assert report["vt_clamp_fired"][0] == 1
    np.testing.assert_allclose(report["vt_depth_raw_m"], [0.05])
    np.testing.assert_allclose(report["vt_depth_clamped_m"], [0.01])
    np.testing.assert_allclose(report["vt_lateral_raw_m"], [0.03])
    np.testing.assert_allclose(report["vt_lateral_clamped_m"], [0.01])


def test_outside_and_small_offset_is_unchanged():
    nominal = np.array([[0.0, 0.0, 0.0]])
    vt = np.array([[0.005, 0.0, 0.02]])
    foot = np.array([[0.0, 0.0, 0.0]])
    normal = np.array([[0.0, 0.0, 1.0]])
    out, report = clamp_vt_positions(nominal, vt, foot, normal, 0.010, 0.010)
    np.testing.assert_allclose(out, vt)
    assert report["vt_clamp_fired"][0] == 0
    assert report["vt_depth_clamped_m"][0] < 0.0


def test_base_to_fixture_and_back():
    # Fixture is the base shifted +1 m in x. The plane is still z = 0 there.
    T = np.eye(4)
    T[0, 3] = 1.0
    nominal = np.array([[0.0, 0.0, 0.02]])
    vt = np.array([[0.03, 0.0, -0.05]])
    out, report = clamp_virtual_target_xyz(_Runtime(), nominal, vt, T)
    np.testing.assert_allclose(out, [[0.01, 0.0, -0.01]], atol=1e-9)
    assert report["vt_clamp_fired"][0] == 1
