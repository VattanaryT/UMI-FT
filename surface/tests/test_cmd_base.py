"""Commanded base swaps only the position origin. Measured output stays today's."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyriteConfig.tasks.umift.umift_type_conversions import action21_postprocess
from surface.backends.hardware import cmd_base
from surface.backends.hardware.r1rel_local import action21_postprocess_local
from surface.datasets.r1rel_local_convert import to_global


def _eye_action():
    action = np.zeros((2, 21), dtype=np.float64)
    action[:, 3] = 1.0
    action[:, 12] = 1.0
    action[:, 0:3] = (0.01, 0.0, 0.0)
    action[:, 9:12] = (0.02, 0.0, 0.0)
    action[:, 18] = 400.0
    return action


def _measured():
    se3 = np.eye(4, dtype=np.float64)
    se3[:3, 3] = (0.4, -0.1, 0.2)
    return se3


def _follow():
    """90 deg about z, so an x delta comes out along y."""
    return np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def _today(action, current_SE3, R_carry):
    """The to_global body before the position-origin switch."""
    arm = int([0][0])
    SE3 = current_SE3[arm]
    absolute, virtual, stiffness, eoat = action21_postprocess(
        action, current_SE3, [0], fix_orientation=False
    )
    p_now = np.asarray(SE3[:3, 3], dtype=np.float64)
    R = np.asarray(R_carry, dtype=np.float64).reshape(3, 3)
    for mats, col in ((absolute[arm], 0), (virtual[arm], 9)):
        p_rel = np.asarray(action[..., col : col + 3], dtype=np.float64)
        mats[..., :3, 3] = p_now + (R @ p_rel.T).T
    return absolute, virtual, stiffness, eoat


def _schedule(xyz, virtual=None):
    cmd = np.zeros((7, 1), dtype=np.float64)
    cmd[:3, 0] = xyz
    cmd[3, 0] = 1.0
    vt = None if virtual is None else np.array(virtual, dtype=np.float64).reshape(1, 7)
    cmd_base.note_chunk(cmd, vt, np.array([20_000.0]))
    return cmd_base.sample_command(10.0)


def test_measured_output_matches_today_bit_for_bit():
    cmd_base.reset()
    cmd_base.set_base_pose("measured")
    action = _eye_action()
    se3 = _measured()
    origin = np.array(se3[:3, 3], copy=True)
    got = to_global(action, [se3], [0], _follow())
    exp = _today(action, [se3], _follow())
    for part in range(4):
        assert np.array_equal(got[part][0], exp[part][0])
    assert np.array_equal(se3[:3, 3], origin)
    # A stored command does not move the measured origin.
    _schedule((9.0, 9.0, 9.0))
    again = to_global(action, [se3], [0], _follow())
    assert np.array_equal(again[0][0], exp[0][0])
    assert cmd_base.compose_translation(origin) is origin
    cmd_base.reset()


def test_commanded_base_keeps_measured_follow_and_obs(monkeypatch):
    cmd_base.reset()
    cmd_base.set_base_pose("commanded")
    seen = {}

    def _fake_follow(SE3):
        seen["SE3"] = np.array(SE3, copy=True)
        return _follow()

    monkeypatch.setattr(
        "surface.backends.hardware.r1rel_local._follow_in_base", _fake_follow
    )
    monkeypatch.setenv("UMIFT_R1REL_LOCAL", "1")
    measured = _measured()
    obs = {"ts_pose_fb_0": np.array(measured, copy=True)}
    live = _schedule((0.2, 0.0, 0.05))
    assert np.allclose(live[:3], (0.2, 0.0, 0.05))
    current = [measured]
    got = action21_postprocess_local(_eye_action(), current, [0])
    assert np.array_equal(seen["SE3"][:3, 3], obs["ts_pose_fb_0"][:3, 3])
    assert np.array_equal(current[0], obs["ts_pose_fb_0"])
    # Position origin is the command. The delta is still in the measured follow frame.
    # R_z(90) @ (0.01, 0, 0) = (0, 0.01, 0). Virtual column is 0.02.
    np.testing.assert_array_equal(got[0][0][:, :3, 3], [[0.2, 0.01, 0.05], [0.2, 0.01, 0.05]])
    np.testing.assert_array_equal(got[1][0][:, :3, 3], [[0.2, 0.02, 0.05], [0.2, 0.02, 0.05]])
    stock = action21_postprocess(_eye_action(), [measured], [0])
    assert np.array_equal(got[0][0][:, :3, :3], stock[0][0][:, :3, :3])
    assert np.array_equal(got[1][0][:, :3, :3], stock[1][0][:, :3, :3])
    cmd_base.reset()
    os.environ.pop("UMIFT_R1REL_LOCAL", None)


def test_rollout_zarr_gets_the_live_command_in_both_modes(tmp_path):
    vt = np.zeros(7, dtype=np.float64)
    vt[:3] = (0.3, -0.2, 0.08)
    vt[3] = 1.0
    for mode in ("measured", "commanded"):
        cmd_base.reset()
        cmd_base.set_base_pose(mode)
        _schedule((0.3, -0.2, 0.1), virtual=vt)
        root = zarr.open(str(tmp_path / mode), mode="w")
        group = root.create_group("horizon_1")
        obs = group.create_group("obs_inference")
        cmd_base.write_live_command(obs)
        pose = np.asarray(obs[cmd_base.LIVE_POSE_KEY])
        virtual = np.asarray(obs[cmd_base.LIVE_VT_KEY])
        times = np.asarray(obs[cmd_base.LIVE_TIME_KEY])
        np.testing.assert_array_equal(pose[:3], (0.3, -0.2, 0.1))
        np.testing.assert_array_equal(virtual[:3], (0.3, -0.2, 0.08))
        assert pose.shape == (7,)
        np.testing.assert_array_equal(times, (10.0,))
    cmd_base.reset()


def test_commanded_nominal_does_not_ratchet_virtual_depth():
    """TCP stays 10 mm short of the surface. The virtual offset must not stack."""
    import PyriteUtility.spatial_math.spatial_utilities as su

    cmd_base.reset()
    cmd_base.set_base_pose("commanded")
    eye = np.eye(4, dtype=np.float64)
    pose9 = su.SE3_to_pose9(eye[None])[0]
    action = np.zeros((1, 21), dtype=np.float64)
    action[0, 0:9] = pose9
    action[0, 9:18] = pose9
    action[0, 0:3] = 0.0
    action[0, 9:12] = (0.0, 0.0, -0.005)
    measured = np.eye(4, dtype=np.float64)
    measured[2, 3] = 0.01
    virtual_z = []
    nominal_z = []
    try:
        for _ in range(5):
            got = to_global(action, [measured], [0], np.eye(3))
            nominal_z.append(float(got[0][0][0, 2, 3]))
            virtual_z.append(float(got[1][0][0, 2, 3]))
            cmd_base.note_chunk(
                su.SE3_to_pose7(got[0][0]),
                su.SE3_to_pose7(got[1][0]),
                np.array([20_000.0]),
            )
            cmd_base.sample_command(10.0)
        np.testing.assert_allclose(nominal_z, 0.01)
        np.testing.assert_allclose(virtual_z, 0.005)
        assert max(virtual_z) - min(virtual_z) < 1e-12
    finally:
        cmd_base.reset()
