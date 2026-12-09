"""Round trip, carry hold, and the stock r1rel path."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "surface"))

import numpy as np
import PyriteUtility.spatial_math.spatial_utilities as su
from scipy.spatial.transform import Rotation

from surface.field.field_v2 import carry_frames
from surface.field.heading_tilt import geodesic_deg
from PyriteConfig.tasks.umift.umift_type_conversions import (
    action21_postprocess,
    action21_to_action_sample,
)
from surface.backends.hardware.r1rel_local import (
    _lookup_follow,
    _packer,
    action21_postprocess_local,
    commit_follow,
    follow_frames,
    follow_step,
    hold_field_jumps,
    install_postprocess,
    local_action,
    rebase_eef_pos,
    reset_online_carry,
    step_carry,
    tangent_flip,
    to_global,
)


def _rot(rng):
    return Rotation.from_rotvec(rng.normal(size=3)).as_matrix()


def _se3(R, p):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def _pack(cmd, vt):
    action = np.zeros((len(cmd), 21), dtype=np.float64)
    action[:, 0:9] = su.SE3_to_pose9(cmd)
    action[:, 9:18] = su.SE3_to_pose9(vt)
    action[:, 18] = 1234.0
    action[:, 19] = 0.25
    action[:, 20] = 3.5
    return action


def _rot_z(deg):
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_round_trip_is_zero():
    rng = np.random.default_rng(0)
    R_now = _rot(rng)
    p_now = rng.normal(size=3)
    SE3 = _se3(R_now, p_now)
    R_carry = _rot(rng)
    cmd = np.stack([_se3(_rot(rng), p_now + rng.normal(size=3)) for _ in range(5)])
    vt = np.stack([_se3(_rot(rng), p_now + rng.normal(size=3)) for _ in range(5)])
    action = _pack(cmd, vt)
    relative = local_action(action, [0], [SE3], R_carry)["sparse"]
    absolute, virtual, stiffness, eoat = to_global(relative, [SE3], [0], R_carry)
    pos_mm = max(
        float(np.max(np.linalg.norm(absolute[0][:, :3, 3] - cmd[:, :3, 3], axis=1))) * 1000.0,
        float(np.max(np.linalg.norm(virtual[0][:, :3, 3] - vt[:, :3, 3], axis=1))) * 1000.0,
    )
    rot_deg = max(
        float(np.max(geodesic_deg(absolute[0][:, :3, :3], cmd[:, :3, :3]))),
        float(np.max(geodesic_deg(virtual[0][:, :3, :3], vt[:, :3, :3]))),
    )
    print(f"round-trip position {pos_mm:.3e} mm  rotation {rot_deg:.3e} deg")
    assert pos_mm < 1e-6
    assert rot_deg < 1e-6
    assert np.array_equal(stiffness[0], action[:, 18])
    assert np.array_equal(eoat[0], action[:, 19:21])


def test_frame_jumps_are_zero():
    eye = np.eye(3)
    jumped = _rot_z(90.0)
    frames = np.stack([eye, jumped])
    tools = np.stack([eye, eye])
    carried = carry_frames(frames, tools)
    assert np.array_equal(carried[0], carried[1])
    assert float(geodesic_deg(carried[0][None], carried[1][None])[0]) == 0.0
    point = np.array([0.4, -0.2, 0.7])
    assert np.array_equal(carried[0].T @ point, carried[1].T @ point)
    one = step_carry(eye, eye, jumped, eye)
    assert np.array_equal(one, eye)
    followed = carry_frames(frames, np.stack([eye, jumped]))
    assert float(geodesic_deg(followed[0][None], followed[1][None])[0]) > 80.0


def test_r1rel_global_path_is_bit_identical():
    rng = np.random.default_rng(1)
    R_now = _rot(rng)
    p_now = rng.normal(size=3)
    SE3 = _se3(R_now, p_now)
    cmd = np.stack([_se3(_rot(rng), p_now + rng.normal(scale=0.01, size=3)) for _ in range(4)])
    vt = np.stack([_se3(_rot(rng), p_now + rng.normal(scale=0.01, size=3)) for _ in range(4)])
    action = _pack(cmd, vt)
    stock = action21_to_action_sample(action, [], [0], [SE3])
    local = local_action(action, [0], [SE3], R_now.copy())
    assert np.array_equal(local["sparse"], stock["sparse"])
    relative = stock["sparse"]
    got = to_global(relative, [SE3], [0], np.array(R_now, copy=True))
    exp = action21_postprocess(relative, [SE3], [0])
    # Positions are always R_carry @ delta. When R_carry is the TCP that matches
    # the stock product to a rounding ulp, without taking the stock function.
    for part in range(4):
        assert np.allclose(got[part][0], exp[part][0], atol=1e-12, rtol=0.0)

    other = _rot(rng)
    changed = local_action(action, [0], [SE3], other)["sparse"]
    assert np.array_equal(changed[:, 3:9], stock["sparse"][:, 3:9])
    assert np.array_equal(changed[:, 12:21], stock["sparse"][:, 12:21])
    assert not np.array_equal(changed[:, 0:3], stock["sparse"][:, 0:3])

    history = rng.normal(size=(6, 3))
    assert rebase_eef_pos(history, R_now, R_now) is history

    os.environ.pop("UMIFT_R1REL_LOCAL", None)
    reset_online_carry()
    flagged = action21_postprocess_local(relative, [SE3], [0])
    plain = action21_postprocess(relative, [SE3], [0])
    assert np.array_equal(flagged[0][0], plain[0][0])
    assert np.array_equal(flagged[1][0], plain[1][0])
    import PyriteConfig.tasks.umift.umift_type_conversions as conversions

    previous = conversions.action21_postprocess
    try:
        install_postprocess()
        via_module = conversions.action21_postprocess(relative, [SE3], [0])
        assert np.array_equal(via_module[0][0], plain[0][0])
        assert np.array_equal(via_module[1][0], plain[1][0])
    finally:
        conversions.action21_postprocess = previous


def test_commit_follow_holds_a_spin_or_a_foot_hop():
    state = {}
    eye = np.eye(3)
    kept = commit_follow(eye, np.zeros(3), state, max_step_deg=10.0, max_hop_m=0.015)
    assert np.allclose(kept, eye)
    spun = commit_follow(_rot_z(20.0), np.zeros(3), state, max_step_deg=10.0, max_hop_m=0.015)
    assert np.allclose(spun, eye)
    assert state["rejected"] == 1
    assert state["deg"] > 19.0
    hopped = commit_follow(eye, np.array([0.0, 0.0, 0.02]), state, max_step_deg=10.0, max_hop_m=0.015)
    assert np.allclose(hopped, eye)
    assert state["rejected"] == 1
    small = commit_follow(_rot_z(4.0), np.array([0.0, 0.0, 0.004]), state, max_step_deg=10.0, max_hop_m=0.015)
    assert state["rejected"] == 0
    assert np.allclose(small, _rot_z(4.0))


def test_hold_field_jumps_keeps_the_frame_before_the_spin():
    frames = np.stack([np.eye(3), _rot_z(20.0), _rot_z(21.0)])
    feet = np.zeros((3, 3))
    held, flags, degs = hold_field_jumps(frames, feet, max_step_deg=10.0, max_hop_m=0.015)
    assert flags.tolist() == [0, 1, 1]
    assert float(degs[1]) > 19.0
    assert np.allclose(held[1], np.eye(3))
    assert np.allclose(held[2], np.eye(3))


def test_follow_flips_tangent_and_limits_rate():
    eye = np.eye(3)
    flipped = tangent_flip(eye)
    stepped = follow_step(eye, flipped, 0.005, 180.0)
    assert float(geodesic_deg(stepped[None], eye[None])[0]) < 1e-8
    times = np.arange(20, dtype=np.float64) * 0.005
    field = np.repeat(_rot_z(90.0)[None], len(times), axis=0)
    out = follow_frames(field, times, eye, 90.0)
    step = geodesic_deg(out[:-1], out[1:])
    assert float(np.max(step)) <= 90.0 * 0.005 + 1e-6
    assert float(step[0]) > 0.4
    assert float(geodesic_deg(out[-1][None], field[-1][None])[0]) < float(
        geodesic_deg(out[0][None], field[-1][None])[0]
    )


def _ready_packer():
    os.environ.pop("UMIFT_FOLLOW_JUMP_GUARD", None)
    reset_online_carry()
    eye = np.eye(3)
    spun = Rotation.from_euler("z", 15.0, degrees=True).as_matrix()
    _packer["R_follow"] = np.stack([eye, spun])
    _packer["t"] = np.array([0.0, 1.0])
    _packer["ready"] = 2
    _packer["query_t"] = 1.0
    _packer["feet"] = np.zeros((2, 3))
    return spun


def test_follow_seed_tcp_off_matches_the_ready_lookup_and_refuses_early():
    os.environ.pop("UMIFT_FOLLOW_SEED_TCP", None)
    from surface.backends.hardware.r1rel_local import follow_seed_tcp_on

    assert follow_seed_tcp_on() is False
    spun = _ready_packer()
    got = _lookup_follow(np.zeros(3), np.eye(3))
    assert np.allclose(got, spun)
    reset_online_carry()
    try:
        _lookup_follow(np.zeros(3), np.eye(3))
        raised = False
    except RuntimeError as err:
        raised = "not ready" in str(err)
    assert raised


def test_follow_seed_tcp_on_uses_the_unready_follow_and_leaves_a_ready_lookup():
    os.environ["UMIFT_FOLLOW_SEED_TCP"] = "1"
    os.environ.pop("UMIFT_FOLLOW_JUMP_GUARD", None)
    try:
        spun = _ready_packer()
        ready = _lookup_follow(np.zeros(3), np.eye(3))
        assert np.allclose(ready, spun)
        _packer["ready"] = 0
        early = _lookup_follow(np.zeros(3), np.rot90(np.eye(3)))
        assert np.allclose(early, spun)
    finally:
        os.environ.pop("UMIFT_FOLLOW_SEED_TCP", None)
        reset_online_carry()
