"""Mold calibration check: pose conversion, thresholds, offset summary."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from surface.labels.fixb_labels import pose7_to_Rp
from surface.backends.hardware.mold_aware_runtime import DEFAULT_FIELD
from surface.eval.mold_calib_check import (
    closest_on_patch,
    expected_xyz,
    filter_tcp_rows,
    fit_fixture_correction,
    fit_rigid_offset,
    kabsch_rigid,
    load_points,
    refuse_protected_extrinsics,
    measure_contact,
    nudge_fixture_transform,
    nudged_extrinsics_path,
    normal_error_deg,
    point_passed,
    pose7_base_to_fixture,
    resolve_field,
    rotvec_to_pose7,
    spot_distance_mm,
    tag_poses_in_fixture,
)
from PyriteEnvSuites.env_runners.umift_env_runner import pose7_batch_to_fixture


def test_train_field_is_the_runtime_default():
    assert resolve_field("train", None) == Path(DEFAULT_FIELD)


def test_field_flag_overrides_mold():
    path = Path("/tmp/other_fixb_field.npz")
    assert resolve_field("heldout", path) == path


def test_rotvec_pose7_matches_runtime_quat_layout():
    pose7 = rotvec_to_pose7(np.array([0.1, -0.2, 0.3, 0.0, 0.0, np.pi / 2]))
    R, p = pose7_to_Rp(pose7.reshape(1, 7))
    assert np.allclose(p[0], [0.1, -0.2, 0.3])
    assert np.allclose(R[0, :, 0], [0.0, 1.0, 0.0], atol=1e-8)
    assert np.allclose(R[0, :, 2], [0.0, 0.0, 1.0], atol=1e-8)


def test_normal_error_is_zero_when_tool_z_is_into_the_mold():
    angle, err = normal_error_deg(np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    assert angle == 180.0
    assert err == 0.0
    assert point_passed(sd_mm=1.0, normal_err_deg=err, sd_fail_mm=3.0, normal_fail_deg=5.0)
    assert not point_passed(sd_mm=4.0, normal_err_deg=0.0, sd_fail_mm=3.0, normal_fail_deg=5.0)
    assert not point_passed(sd_mm=0.0, normal_err_deg=6.0, sd_fail_mm=3.0, normal_fail_deg=5.0)


def test_yaml_defines_six_corners_in_fixture_axes():
    catalog = load_points()
    labels = [p["label"] for p in catalog["points"]]
    assert labels == [
        "flange_l_near",
        "flange_l_far",
        "flange_r_near",
        "flange_r_far",
        "wall_l_near",
        "wall_r_far",
    ]
    assert np.allclose(catalog["stringer_axis"], [1.0, 0.0, 0.0])
    assert np.allclose(catalog["across_axis"], [0.0, 0.0, 1.0])
    assert np.allclose(catalog["crown_normal"], [0.0, -1.0, 0.0])
    assert catalog["spot_warn_mm"] == 20.0
    by_label = {p["label"]: p for p in catalog["points"]}
    left = expected_xyz(by_label["flange_l_near"], "train")
    right = expected_xyz(by_label["flange_r_near"], "train")
    far = expected_xyz(by_label["flange_l_far"], "train")
    assert left[2] > right[2]
    assert left[0] > far[0]


def test_patch_match_ignores_a_closer_vertex_outside_the_target():
    target = np.zeros(3)
    patch_vertex = np.zeros(3)
    tcp = np.array([0.05, 0.02, 0.0])
    decoy = np.array([0.07, 0.0, 0.0])
    vertices = np.stack([patch_vertex, decoy, np.array([0.02, 0.0, 0.0])])
    foot = closest_on_patch(tcp, target, vertices, radius_m=0.060)
    assert foot is not None
    assert np.allclose(foot, [0.02, 0.0, 0.0])
    src = np.stack([tcp, tcp + np.array([0.3, 0.0, 0.1])])
    dst = src - np.array([0.04, 0.02, 0.0])
    fit = kabsch_rigid(src, dst)
    assert fit["rms_m"] < 1e-9
    assert np.allclose(fit["t_m"], [-0.04, -0.02, 0.0], atol=1e-9)


def test_working_surface_points_stay_on_the_stringer():
    path = _SCRIPTS / "configs" / "mold_calib_points_working.yaml"
    catalog = load_points(path)
    labels = [p["label"] for p in catalog["points"]]
    assert 6 <= len(labels) <= 8
    assert "crown_near" in labels and "crown_far" in labels
    assert any(name.startswith("wall_l_") for name in labels)
    assert any(name.startswith("wall_r_") for name in labels)
    assert any(name.startswith("flange_l_") for name in labels)
    assert any(name.startswith("flange_r_") for name in labels)
    xs, zs = [], []
    for point in catalog["points"]:
        xyz = expected_xyz(point, "train")
        xs.append(xyz[0])
        zs.append(xyz[2])
        assert -0.40 < xyz[0] < -0.01
        assert -0.05 < xyz[2] < 0.20
    assert max(xs) - min(xs) > 0.25
    assert max(zs) - min(zs) > 0.10


def test_april_tags_map_from_the_master_tag_into_the_fixture():
    path = Path("/home/boeing/umi_ft_ws/ee_tag_traj/configs/example_stringer.yaml")
    poses = tag_poses_in_fixture(path)
    by_id = {item["id"]: item["xyz_m"] for item in poses}
    assert [item["id"] for item in poses] == [0, 1, 2, 3]
    assert np.allclose(by_id[0], [0.0, 0.0, 0.0])
    assert np.allclose(by_id[1], [-0.380, 0.0, 0.0])
    assert np.allclose(by_id[2], [0.0, 0.0, 0.1356])
    assert np.allclose(by_id[3], [-0.380, 0.0, 0.1356])
    assert np.allclose(poses[0]["R"][:, 2], [0.0, -1.0, 0.0])


def test_rigid_offset_recovers_translation_and_yaw():
    feet = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.0, 0.0, 0.3],
            [0.4, 0.0, -0.2],
            [0.05, -0.03, 0.1],
            [0.35, -0.03, -0.05],
        ]
    )
    center = feet.mean(axis=0)
    t = np.array([0.004, 0.001, -0.002])
    omega = np.array([0.0, -0.02, 0.0])
    tcp = feet + t + np.cross(omega, feet - center)
    fit = fit_rigid_offset(feet, tcp, [1, 0, 0], [0, 0, 1], [0, -1, 0])
    assert np.allclose(fit["t_m"], t, atol=1e-9)
    assert abs(fit["along_m"] - 0.004) < 1e-9
    assert abs(fit["across_m"] - (-0.002)) < 1e-9
    assert abs(fit["crown_m"] - (-0.001)) < 1e-9
    assert abs(fit["yaw_deg"] - np.degrees(0.02)) < 1e-6
    assert fit["resid_rms_m"] < 1e-9


def test_spot_distance_is_millimeters():
    assert abs(spot_distance_mm([0.0, 0.0, 0.0], [0.02, 0.0, 0.0]) - 20.0) < 1e-9


def test_fixture_map_matches_the_runner():
    rng = np.random.default_rng(0)
    pose7 = np.zeros((2, 7))
    pose7[:, 0:3] = rng.normal(size=(2, 3))
    pose7[:, 3] = 1.0
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = [0.1, -0.2, 0.3]
    assert np.allclose(
        pose7_base_to_fixture(pose7, T),
        pose7_batch_to_fixture(pose7, T),
    )


class _FakeRuntime:
    def __init__(self):
        self.seen = None

    def fill_obs_raw(self, obs, robot_id=0):
        self.seen = np.asarray(obs["ts_pose_fb_0"], dtype=np.float64).copy()
        p = self.seen[0, :3]
        normal = np.array([0.0, -1.0, 0.0])
        foot = p - np.array([0.0, -0.001, 0.0])
        return {
            "sd": np.array([0.001]),
            "normal": normal.reshape(1, 3),
            "x_s": foot.reshape(1, 3),
        }


def test_fixture_translation_closes_a_constant_gap():
    feet = np.array(
        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [-0.2, 0.0, 0.15], [0.1, 0.0, -0.2]]
    )
    gap = np.array([0.004, 0.018, -0.003])

    def query(point):
        distance = np.linalg.norm(feet - np.asarray(point).reshape(3), axis=1)
        return feet[int(np.argmin(distance))].copy()

    fit = fit_fixture_correction(feet + gap, np.eye(4), query)
    assert fit["rotation_applied"] is False
    assert np.allclose(fit["translation_m"], -gap, atol=1e-6)
    assert fit["rms_after_m"] < 1e-6
    assert abs(fit["rms_before_m"] - np.linalg.norm(gap)) < 1e-6


def test_yaw180_then_translation_undoes_a_half_turn():
    feet = np.array(
        [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [-0.2, 0.0, 0.15], [0.1, 0.0, -0.2]]
    )
    center = feet.mean(axis=0)
    yaw = np.diag([-1.0, 1.0, -1.0])
    gap = np.array([0.01, -0.02, 0.004])
    base = (yaw @ (feet - center).T).T + center + gap

    def query(point):
        distance = np.linalg.norm(feet - np.asarray(point).reshape(3), axis=1)
        return feet[int(np.argmin(distance))].copy()

    plain = fit_fixture_correction(base, np.eye(4), query)
    spun = fit_fixture_correction(base, np.eye(4), query, yaw180=True)
    assert plain["yaw180_applied"] is False
    assert plain["rms_after_m"] > 0.05
    assert spun["yaw180_applied"] is True
    assert spun["rms_after_m"] < 1e-6


def test_nudge_is_identity_at_zero_and_matches_a_half_turn():
    from surface.eval.mold_calib_check import _yaw180_about

    center = np.array([0.1, -0.2, 0.3])
    base = np.eye(4)
    base[:3, 3] = [0.4, 0.5, -0.6]
    assert np.allclose(nudge_fixture_transform(base, np.zeros(3), 0.0, center), base)
    shift = np.array([0.01, -0.02, 0.003])
    nudged = nudge_fixture_transform(base, shift, 180.0, center)
    spun = _yaw180_about(base, center)
    spun[:3, 3] = spun[:3, 3] + shift
    assert np.allclose(nudged, spun)


def test_filter_keeps_the_first_crown_center():
    rows = [
        {"label": "crown_center", "unix_s": "1.0"},
        {"label": "crown_center", "unix_s": "2.0"},
        {"label": "april_tag_crown_right", "unix_s": "3.0"},
        {"label": "crown_left", "unix_s": "4.0"},
        {"label": "small_crown_center", "unix_s": "5.0"},
        {"label": "concave_center", "unix_s": "6.0"},
    ]
    kept, dropped = filter_tcp_rows(
        rows,
        drop_labels=("april_tag_crown_right", "small_crown_center"),
        drop_unix=(2.0,),
    )
    assert [row["label"] for row in kept] == ["crown_center", "crown_left", "concave_center"]
    assert len(dropped) == 3


def test_fit_refuses_the_orange_yaml_name():
    try:
        refuse_protected_extrinsics(Path("/tmp/layup_workcell_extrinsics_20261116_orange.yaml"))
    except RuntimeError:
        return
    raise AssertionError("orange yaml was accepted")


def test_fit_refuses_blue_eye():
    try:
        refuse_protected_extrinsics(
            Path("/tmp/layup_workcell_extrinsics_20261202_blue_eye.yaml")
        )
    except RuntimeError:
        return
    raise AssertionError("blue_eye yaml was accepted")


def test_nudge_save_is_timestamped_and_refuses_an_existing_file(tmp_path):
    when = datetime(2026, 12, 11, 9, 4, 5)
    path = nudged_extrinsics_path(tmp_path, when)
    assert path.name == "layup_workcell_extrinsics_20261211_090405.yaml"
    assert "blue_eye" not in path.name
    path.write_text("already\n")
    try:
        nudged_extrinsics_path(tmp_path, when)
    except RuntimeError as exc:
        assert "overwrite" in str(exc)
        return
    raise AssertionError("existing nudge yaml was accepted")


def test_measure_contact_uses_fill_obs_raw_on_the_fixture_pose():
    runtime = _FakeRuntime()
    T = np.eye(4)
    pose7 = rotvec_to_pose7(np.array([0.0, 0.2, 0.4, -np.pi / 2, 0.0, 0.0]))
    sample = measure_contact(runtime, T, pose7)
    assert np.allclose(runtime.seen[0], pose7)
    assert abs(sample["sd_m"] - 0.001) < 1e-12
    assert sample["normal_error_deg"] < 1e-6
