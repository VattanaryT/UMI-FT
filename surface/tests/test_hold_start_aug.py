"""Hold-start history: still pose, unloaded wrench, repeated RGB. Labels stay."""

import numpy as np
import torch

from surface.datasets.hold_start_aug import (
    HOLD_WRENCH_MEAN,
    HOLD_WRENCH_STD,
    apply_hold_start,
    augment_if_qualified,
    label_presses,
    stroke_start_mask,
)

# 2026-11-24_liftos_hw_pe_guard h0, obs_policy robot0_eef_wrench_left, 118 steps.
# |F| mean is 0.521 N.
MEASURED_MEAN = np.array(
    [-0.08380536, 0.01104782, 0.42815029, -0.0072417, 0.00618778, -0.12300078]
)
MEASURED_STD = np.array(
    [0.23834625, 0.16846602, 0.12454307, 0.00444129, 0.00563907, 0.00510515]
)
# np.random.default_rng(1).normal(MEASURED_MEAN, MEASURED_STD, size=(3, 6))
SEEDED_WRENCH = np.array(
    [
        [-0.00143666, 0.14946256, 0.46930394, -0.0130294, 0.01129315, -0.12072197],
        [-0.21178615, 0.10894647, 0.47355526, -0.00593537, 0.00634806, -0.12020973],
        [-0.25933643, -0.01639697, 0.36810567, -0.00458205, 0.00641178, -0.12449382],
    ]
)


def _window():
    obs = {
        "robot0_eef_pos": np.arange(12, dtype=np.float32).reshape(4, 3),
        "robot0_eef_rot_axis_angle": np.arange(24, dtype=np.float32).reshape(4, 6),
        "rgb_0": np.arange(4 * 3 * 2 * 2, dtype=np.float32).reshape(4, 3, 2, 2),
        "robot0_eef_wrench_left": np.full((3, 6), 40.0, dtype=np.float32),
        "robot0_eef_wrench_right": np.full((3, 6), 7.0, dtype=np.float32),
        "robot0_mold_geom": np.arange(4 * 5, dtype=np.float32).reshape(4, 5),
    }
    action = np.zeros((8, 10), dtype=np.float32)
    action[:, 2] = 0.01
    return obs, action


def test_pose_rgb_and_mold_history_are_constant_only_when_augmented():
    obs, action = _window()
    action[0, 2] = -0.004
    before = {key: value.copy() for key, value in obs.items()}
    keys = ("robot0_eef_pos", "robot0_eef_rot_axis_angle", "rgb_0", "robot0_mold_geom")
    assert augment_if_qualified(obs, action, False, np.random.default_rng(0), p=1.0)
    for key in keys:
        assert not np.allclose(before[key][:-1], before[key][-1])
        assert np.allclose(obs[key], before[key][-1])

    skipped, idle = _window()
    skipped_before = {key: value.copy() for key, value in skipped.items()}
    assert not augment_if_qualified(skipped, idle, False, np.random.default_rng(0), p=1.0)
    for key in keys:
        assert np.array_equal(skipped[key], skipped_before[key])


def test_hold_noise_matches_the_h0_measurement():
    assert np.allclose(HOLD_WRENCH_MEAN, MEASURED_MEAN)
    assert np.allclose(HOLD_WRENCH_STD, MEASURED_STD)


def test_augmented_history_is_a_hold_and_the_label_is_unchanged():
    obs, action = _window()
    action[0, 2] = -0.004
    label = action.copy()
    current_pos = obs["robot0_eef_pos"][-1].copy()
    current_rot = obs["robot0_eef_rot_axis_angle"][-1].copy()
    current_rgb = obs["rgb_0"][-1].copy()
    right = obs["robot0_eef_wrench_right"].copy()
    current_geom = obs["robot0_mold_geom"][-1].copy()

    assert augment_if_qualified(obs, action, False, np.random.default_rng(0), p=1.0)

    assert np.array_equal(action, label)
    assert np.allclose(obs["robot0_eef_pos"], current_pos)
    assert np.allclose(obs["robot0_eef_rot_axis_angle"], current_rot)
    assert np.allclose(obs["rgb_0"], current_rgb)
    assert np.allclose(obs["robot0_mold_geom"], current_geom)
    assert not np.allclose(obs["robot0_eef_wrench_left"], 40.0)
    assert np.allclose(obs["robot0_eef_wrench_right"], right)
    assert label_presses(action)


def test_wrench_draw_matches_the_seeded_hold_distribution():
    obs, _ = _window()
    current_pos = obs["robot0_eef_pos"][-1].copy()
    apply_hold_start(obs, np.random.default_rng(1))
    assert np.allclose(obs["robot0_eef_wrench_left"], SEEDED_WRENCH)
    assert np.allclose(obs["robot0_eef_pos"], current_pos)
    assert np.allclose(obs["rgb_0"], obs["rgb_0"][-1])


def test_unqualified_and_zero_probability_leave_the_window():
    obs, action = _window()
    before = {key: value.copy() for key, value in obs.items()}
    assert not label_presses(action)
    assert not augment_if_qualified(obs, action, False, np.random.default_rng(1), p=1.0)
    assert all(np.array_equal(obs[key], before[key]) for key in obs)

    action[1, 2] = -0.003
    assert label_presses(action)
    assert not augment_if_qualified(obs, action, False, np.random.default_rng(1), p=0.0)
    assert all(np.array_equal(obs[key], before[key]) for key in obs)

    late = np.zeros((8, 10), dtype=np.float32)
    late[:, 2] = 0.01
    late[5, 2] = -0.02
    assert not label_presses(late)


def test_stroke_start_qualifies_when_the_first_steps_do_not_press():
    obs, action = _window()
    assert augment_if_qualified(obs, action, True, np.random.default_rng(1), p=1.0)
    assert not np.allclose(obs["robot0_eef_wrench_left"], 40.0)

    dn = np.ones(20)
    dn[5:12] = -0.01
    mask = stroke_start_mask(dn, min_samples=4, edge=3)
    assert mask[5:8].all()
    assert not mask[4] and not mask[8]
    short = np.ones(10)
    short[2:4] = -0.01
    assert not stroke_start_mask(short, min_samples=4, edge=3).any()


def test_missing_rgb_still_holds_pose_and_wrench():
    obs, _ = _window()
    del obs["rgb_0"]
    current_pos = obs["robot0_eef_pos"][-1].copy()
    apply_hold_start(obs, np.random.default_rng(1))
    assert np.allclose(obs["robot0_eef_pos"], current_pos)
    assert np.allclose(obs["robot0_eef_wrench_left"], SEEDED_WRENCH)


def test_torch_history_is_updated_in_place():
    obs, _ = _window()
    obs = {key: torch.from_numpy(value) for key, value in obs.items()}
    apply_hold_start(obs, np.random.default_rng(1))
    assert torch.allclose(obs["robot0_eef_pos"], obs["robot0_eef_pos"][-1].expand_as(obs["robot0_eef_pos"]))
    assert torch.allclose(obs["rgb_0"], obs["rgb_0"][-1].expand_as(obs["rgb_0"]))
    assert torch.allclose(obs["robot0_eef_wrench_left"], torch.as_tensor(SEEDED_WRENCH, dtype=torch.float32))
