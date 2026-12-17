"""A clamped field query is not the same thing as a stored relaxed cell."""

import numpy as np

from surface.field.fixb_diffused_field import DiffusedOrientationField
from surface.field.freespace_coverage import coverage_report


def _volume(path, pad=0.04, cell=0.04):
    verts = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]], dtype=np.float64)
    origin = verts.min(0) - pad
    extent = (verts.max(0) - verts.min(0)) + 2.0 * pad
    shape = tuple(int(round(extent[d] / cell)) + 1 for d in range(3))
    grid = np.zeros(shape + (4,), dtype=np.float32)
    grid[..., 3] = 1.0
    np.savez(path, grid=grid, origin=origin, cell=np.float64(cell), vertices=verts)
    return grid, origin, cell


def test_volume_past_the_pad_is_not_relaxed(tmp_path):
    path = tmp_path / "volume.npz"
    grid, origin, cell = _volume(path)
    report = coverage_report(path, np.array([0.02, 0.10]))
    assert report["stored"] == "volume"
    assert abs(report["pad_m"] - 0.04) < 1e-9
    assert report["band_m"] == 0.05
    assert [bool(v) for v in report["inside_relaxed"]] == [True, False]
    # Outside the box, rotations() still returns a quaternion. That is the clamp.
    far = DiffusedOrientationField(grid, origin, cell).rotations([[0.0, 0.0, 1.0]])
    assert np.isfinite(far).all()
    assert coverage_report(path, np.array([1.0]))["fraction_inside_relaxed"] == 0.0


def test_explicit_pad_and_band_override_the_sim_defaults(tmp_path):
    path = tmp_path / "wide.npz"
    grid = np.zeros((2, 2, 2, 4), dtype=np.float32)
    grid[..., 3] = 1.0
    np.savez(
        path,
        grid=grid,
        origin=np.zeros(3),
        cell=np.float64(0.004),
        pad=np.float64(0.16),
        band=np.float64(0.14),
    )
    report = coverage_report(path, np.array([0.136]))
    assert report["pad_m"] == 0.16
    assert report["band_m"] == 0.14
    assert bool(report["inside_relaxed"][0]) is True


def test_surface_mesh_stores_no_relaxed_band(tmp_path):
    path = tmp_path / "surface.npz"
    verts = np.zeros((2, 3), dtype=np.float64)
    np.savez(path, vertices=verts, faces=np.zeros((1, 3), dtype=np.int64))
    report = coverage_report(path, np.array([0.01, 0.10]))
    assert report["stored"] == "surface"
    assert report["fraction_inside_relaxed"] == 0.0
    assert report["approach_max_m"] == 0.10
