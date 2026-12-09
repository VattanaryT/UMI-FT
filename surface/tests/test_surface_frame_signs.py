"""Outward normal, signed distance, and F·n on a synthetic plane.

Positive distance is outside the mold. Positive F·n is the surface pushing
back along that outward normal. Negative F·n rejects the episode.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.labels.filter_episodes import load_thresholds, scan_episode  # noqa: E402
from surface.field.fixb_field import FixBMoldField, orthonormal_frames  # noqa: E402

THRESHOLDS = SCRIPTS / "configs" / "filter_episodes.yaml"
OUTWARD = np.array([0.0, 0.0, 1.0])


def _plane(path: Path) -> FixBMoldField:
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    frames = np.broadcast_to(np.eye(3), (4, 3, 3)).copy()
    np.savez(
        path,
        vertices=vertices,
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        normals=np.tile(OUTWARD, (4, 1)),
        frames=frames,
        curv_tensor=np.zeros((4, 3, 3)),
    )
    return FixBMoldField(path)


def _episode(force_z: float) -> dict:
    count = 5
    times = np.arange(count, dtype=np.float64) * 0.01
    pose = np.zeros((count, 7), dtype=np.float64)
    pose[:, 3] = 1.0
    wrench = np.zeros((count, 6), dtype=np.float64)
    wrench[:, 2] = force_z
    return {
        "robot_time_stamps_0": times,
        "ts_pose_fb_0": pose,
        "mold_signed_distance_0": np.full(count, 0.001),
        "mold_normal_0": np.tile(OUTWARD, (count, 1)),
        "wrench_left_0": wrench,
        "wrench_time_stamps_0": times,
    }


def test_outward_normal_and_signed_distance(tmp_path):
    tangent = np.array([1.0, 0.0, 0.0])
    frame = orthonormal_frames(tangent, OUTWARD)
    assert np.allclose(frame[:, 2], OUTWARD)
    assert np.allclose(frame[:, 1], np.cross(OUTWARD, frame[:, 0]))
    assert np.linalg.det(frame) > 0.0

    field = _plane(tmp_path / "plane.npz")
    got = field.query(np.array([[0.2, 0.3, 0.40], [0.2, 0.3, -0.15]]))
    assert np.allclose(got["R"][0, :, 2], OUTWARD, atol=1e-6)
    assert np.allclose(got["R"][1, :, 2], OUTWARD, atol=1e-6)
    assert got["sd"][0] > 0.0
    assert got["sd"][1] < 0.0
    assert abs(float(got["sd"][0]) - 0.40) < 1e-6
    assert abs(float(got["sd"][1]) - (-0.15)) < 1e-6


def test_force_along_outward_normal_is_positive(tmp_path):
    del tmp_path
    thresholds = load_thresholds(THRESHOLDS)
    push = scan_episode(_episode(10.0), thresholds)
    pull = scan_episode(_episode(-10.0), thresholds)
    assert push["neg"] is False and push["neg_frac"] == 0.0
    assert pull["neg"] is True and pull["neg_frac"] == 1.0
