"""v2 sign rule, lateral recovery, and the 1 s lateral scale."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

from surface.field.fixb_smooth_field import propagate_t1  # noqa: E402
from surface.backends.hardware.r1rel_local import SIGN_MOTION_M, causal_sign_frames, tangent_flip  # noqa: E402
from surface.datasets.r1rel_local_dataset import (  # noqa: E402
    UmiFTDatasetR1RelLocal,
    draw_lateral_offset,
    lateral_recovery,
    recovery_weight,
)
from surface.datasets.r1rel_local_v2_normalizer import lowpass_lateral  # noqa: E402


def test_propagate_t1_uses_vertices_the_episode_has_not_reached():
    t1 = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    edges = np.array([[0, 1], [1, 2]])
    signed = propagate_t1(t1, edges)
    assert np.dot(signed[2], signed[0]) > 0.0


def test_episode_start_ignores_future_motion():
    frames = np.stack([np.eye(3), tangent_flip(np.eye(3)), tangent_flip(np.eye(3))])
    feet = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.04, 0.0, 0.0]])
    out = causal_sign_frames(frames, feet)
    assert np.allclose(out[0], frames[0])
    assert np.dot(out[1][:, 0], feet[1] - feet[0]) > 0.0
    changed = feet.copy()
    changed[-1, 1] = -1.0
    assert np.allclose(causal_sign_frames(frames, changed)[0], out[0])


def test_short_step_holds_the_past_sign():
    frames = np.stack([np.eye(3), tangent_flip(np.eye(3))])
    feet = np.array([[0.0, 0.0, 0.0], [0.0, SIGN_MOTION_M * 0.1, 0.0]])
    out = causal_sign_frames(frames, feet)
    assert np.dot(out[1][:, 0], out[0][:, 0]) > 0.0


def test_recovery_starts_on_the_shifted_state_and_ends_on_the_demo():
    weight = recovery_weight(64)
    assert weight[0] == 0.0
    assert abs(weight[-1] - 1.0) < 1e-12
    assert np.all(np.diff(weight) > 0.0)
    action = np.zeros((64, 21), dtype=np.float64)
    action[:, 1] = 0.2
    action[:, 10] = -0.1
    action[:, 18] = 3000.0
    eef = np.zeros((8, 3), dtype=np.float64)
    eef[:, 1] = 0.01
    lateral_recovery(action, eef, 0.01)
    # step 0 target t2 moves with the state; the last step is the demo again
    assert abs(action[0, 1] - 0.19) < 1e-12
    assert abs((action[0, 1] - eef[-1, 1]) - (0.2 - 0.01)) < 1e-12
    assert abs(action[-1, 1] - 0.2) < 1e-12
    assert abs(action[-1, 10] - (-0.1)) < 1e-12
    assert np.all(action[:, 18] == 3000.0)
    assert np.allclose(eef[:, 1], 0.0)


def _bare_dataset(seed: int) -> UmiFTDatasetR1RelLocal:
    ds = object.__new__(UmiFTDatasetR1RelLocal)
    ds._aug_seed = seed
    ds._rng = None
    return ds


def test_worker_rng_uses_worker_info_seed(monkeypatch):
    import torch.utils.data as data

    monkeypatch.setattr(data, "get_worker_info", lambda: type("Info", (), {"seed": 12345})())
    first = _bare_dataset(7)._worker_rng()
    second = _bare_dataset(7)._worker_rng()
    expect = np.random.default_rng(12345)
    assert first.random() == second.random() == expect.random()


def test_worker_rng_without_workers_uses_configured_seed(monkeypatch):
    import torch.utils.data as data

    monkeypatch.setattr(data, "get_worker_info", lambda: None)
    got = _bare_dataset(7)._worker_rng()
    assert got.random() == np.random.default_rng(7).random()


def test_offset_draw_changes_every_call_and_stays_inside_10mm():
    rng = np.random.default_rng(0)
    draws = np.array([draw_lateral_offset(rng, 0.5, 0.01) for _ in range(2000)])
    hit = draws != 0.0
    assert 0.45 < hit.mean() < 0.55
    assert np.max(np.abs(draws)) <= 0.01 + 1e-12
    same = np.random.default_rng(0)
    first = draw_lateral_offset(same, 1.0, 0.01)
    second = draw_lateral_offset(same, 1.0, 0.01)
    assert first != second
    quiet = np.random.default_rng(0)
    assert all(draw_lateral_offset(quiet, 0.0, 0.01) == 0.0 for _ in range(20))
    assert float(quiet.random()) == float(np.random.default_rng(0).random())


def test_sign_decides_from_the_anchor_not_each_sample():
    n = 8
    frames = np.stack([np.eye(3)] * n)
    feet = np.zeros((n, 3))
    feet[:, 0] = -0.001 * np.arange(n)
    out = causal_sign_frames(frames, feet)
    assert np.dot(out[4][:, 0], [1.0, 0.0, 0.0]) > 0.0
    assert np.dot(out[5][:, 0], [-1.0, 0.0, 0.0]) > 0.0
    assert np.dot(out[6][:, 0], [-1.0, 0.0, 0.0]) > 0.0
    head = causal_sign_frames(frames[:4], feet[:4])
    carried = causal_sign_frames(
        frames[4:], feet[4:], prev_frame=head[-1], prev_anchor=feet[0]
    )
    stale = causal_sign_frames(
        frames[4:], feet[4:], prev_frame=head[-1], prev_anchor=feet[3]
    )
    assert np.allclose(carried, out[4:])
    assert np.dot(stale[1][:, 0], [1.0, 0.0, 0.0]) > 0.0


def test_augmented_sample_matches_in_the_carry_world_frame():
    """Obs and action xyz are carry-frame offsets from the query TCP.

    Obs: umift_type_conversions.py relative-to-newest, then
    r1rel_local_convert.rebase_eef_pos. Action: r1rel_local_convert.local_action
    writes R_carry.T @ (p - p_now) into columns 0:3 and 9:12. Column 1 is t2.
    """
    import pickle

    import torch
    import PyriteUtility.spatial_math.spatial_utilities as su

    from surface.datasets.r1rel_local_convert import action_local, obs_local, reset_query_carry, set_query_carry

    t2 = np.array([0.0, 0.0, 1.0])
    carry = np.column_stack([np.array([1.0, 0.0, 0.0]), t2, np.array([0.0, -1.0, 0.0])])
    assert abs(np.linalg.det(carry) - 1.0) < 1e-12
    p_now = np.array([0.2, -0.1, 0.4])
    delta = 0.01
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, 3] = p_now
    poses[0, :3, 3] = p_now - 0.008 * t2
    pose9 = su.SE3_to_pose9(poses)
    obs = {
        "robot0_eef_pos": pose9[:, :3].astype(np.float32),
        "robot0_eef_rot_axis_angle": pose9[:, 3:].astype(np.float32),
    }
    shape = {
        "obs": {
            "robot0_eef_pos": {"type": "low_dim"},
            "robot0_eef_rot_axis_angle": {"type": "low_dim"},
        },
        "sample": {
            "obs": {
                "sparse": {
                    "robot0_eef_pos": {"horizon": 4},
                    "robot0_eef_rot_axis_angle": {"horizon": 4},
                }
            }
        },
        "pose_frames": {"obs": "relative", "action": "relative"},
    }
    token = set_query_carry(carry)
    try:
        processed, base = obs_local(obs, {}, shape, None, [0], ignore_rgb=True)
    finally:
        reset_query_carry(token)
    eef = np.array(processed["sparse"]["robot0_eef_pos"], dtype=np.float64, copy=True)
    horizon = 8
    raw_action = np.zeros((horizon, 21), dtype=np.float64)
    for i in range(horizon):
        target = np.eye(4)
        target[:3, 3] = p_now if i < horizon - 1 else p_now + 0.02 * t2
        raw_action[i, 0:9] = su.SE3_to_pose9(target[None])[0]
        raw_action[i, 9:18] = raw_action[i, 0:9]
        raw_action[i, 18] = 3000.0
    token = set_query_carry(carry)
    try:
        converted = action_local(raw_action, [], [0], base)
    finally:
        reset_query_carry(token)
    demo = np.array(converted["sparse"], dtype=np.float64, copy=True)
    action = demo.copy()
    shifted = eef.copy()
    lateral_recovery(action, shifted, delta)

    def world(rel):
        return p_now + carry @ np.asarray(rel, dtype=np.float64).reshape(3)

    assert np.linalg.norm(world(action[0, 0:3]) - world(shifted[-1])) < 0.001
    assert np.linalg.norm(world(action[0, 9:12]) - world(shifted[-1])) < 0.001
    assert abs(float(action[-1, 1]) - float(demo[-1, 1])) < 0.001
    assert abs(float(action[-1, 10]) - float(demo[-1, 10])) < 0.001
    last = world(action[-1, 0:3])
    demo_last = world(demo[-1, 0:3])
    assert abs(float(t2 @ (last - p_now)) - float(t2 @ (demo_last - p_now))) < 0.001

    raw_in = torch.from_numpy(eef.astype(np.float32))
    aug_in = torch.from_numpy(shifted.astype(np.float32))
    assert not torch.allclose(raw_in, aug_in)
    pkl = SCRIPTS / "datasets" / "assets" / "normalizers" / "oct_v35_h4s_r1rel_local_v2_action_pose_normalizer_68f2db3362a2.pkl"
    normalizer = pickle.load(pkl.open("rb"))
    assert not torch.allclose(
        normalizer["robot0_eef_pos"].normalize(raw_in),
        normalizer["robot0_eef_pos"].normalize(aug_in),
    )


def test_long_dt_path_defaults_to_v35():
    import inspect

    from surface.datasets.fixb_r1rel_dataset import V35_LONG_DT

    params = inspect.signature(UmiFTDatasetR1RelLocal.__init__).parameters
    assert params["long_dt_mask_path"].default == V35_LONG_DT
    assert "v3.5" in params["long_dt_mask_path"].default
    assert params["exclusion_stats_path"].default is None


def test_lowpass_shrinks_a_fast_lateral_channel():
    step = np.linspace(0.0, 4.0, 64, dtype=np.float32)
    action = np.zeros((64, 21), dtype=np.float32)
    action[:, 1] = 0.01 * np.sin(2 * np.pi * step / 0.05)
    action[:, 0] = step
    smooth = lowpass_lateral(action, dt_s=1.0 / 15.0)
    assert np.ptp(smooth[:, 1]) < np.ptp(action[:, 1]) * 0.5
    assert np.allclose(smooth[:, 0], action[:, 0])
