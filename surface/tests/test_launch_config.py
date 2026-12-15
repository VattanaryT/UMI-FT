"""Launch yaml resolution. Does not start the runner."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[2] / "surface"
sys.path.insert(0, str(SCRIPTS))

import surface.backends.hardware.launch as launch  # noqa: E402
from surface.backends.hardware.r1rel_local import (  # noqa: E402
    _lookup_follow,
    assert_decode_matches_clamp,
    clamp_inward_normal,
    reset_online_carry,
)

DEC01 = SCRIPTS / "configs" / "launch" / "r1rel_local_dec01.yaml"
TRAIN_FIELD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz"
)
LOG_5845 = (
    "/home/boeing/data/control_log/r1rel_local_e195_trainmold/"
    "oct_v35_h4s_r1rel_local_e-1_rollout1_1796165845"
)
LOG_8206 = (
    "/home/boeing/data/control_log/"
    "oct_v35_h4s_r1rel_local_e-1_rollout1_1796168206"
)
ACCUM = SCRIPTS / "configs" / "launch" / "r1rel_local_dec01_accum.yaml"


def test_every_launch_yaml_resolves():
    paths = sorted((SCRIPTS / "configs" / "launch").glob("*.yaml"))
    assert paths
    for path in paths:
        cfg = launch.resolve(path)
        assert cfg["mode"] in ("r1rel_local", "v4")
        assert cfg["field"]


def test_unknown_key_raises(tmp_path):
    text = (SCRIPTS / "configs" / "launch" / "base.yaml").read_text()
    path = tmp_path / "extra.yaml"
    path.write_text(text + "not_a_flag: true\n")
    with pytest.raises(RuntimeError):
        launch.resolve(path)


def test_missing_key_raises(tmp_path):
    data = yaml.safe_load((SCRIPTS / "configs" / "launch" / "base.yaml").read_text())
    del data["exec_horizon"]
    path = tmp_path / "short.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(RuntimeError):
        launch.resolve(path)


def test_v4_plus_r1rel_flags_raises(tmp_path):
    path = tmp_path / "both.yaml"
    path.write_text(
        "extends: " + str(SCRIPTS / "configs" / "launch" / "base.yaml") + "\n"
        "mode: v4\n"
        "follow_seed_tcp: true\n"
    )
    with pytest.raises(RuntimeError, match="v4"):
        launch.resolve(path)


def test_thin_mold_null_field_raises(tmp_path):
    path = tmp_path / "thin.yaml"
    path.write_text(
        "extends: " + str(SCRIPTS / "configs" / "launch" / "base.yaml") + "\n"
        "mold: thin_stringer\n"
    )
    with pytest.raises(RuntimeError, match="field is null"):
        launch.resolve(path)


def test_log_dir_defaults_under_vtevy_rollouts(tmp_path):
    cfg = launch.resolve(DEC01)
    assert cfg["log_dir"] == "/mnt/data/umidata/ft/vtevy/rollouts/r1rel_local_dec01"
    saved = dict(os.environ)
    try:
        launch.apply(cfg)
        assert os.environ["PYRITE_CONTROL_LOG_FOLDERS"] == cfg["log_dir"]
        assert os.environ["UMIFT_RUN_DIR"] == cfg["log_dir"]
    finally:
        os.environ.clear()
        os.environ.update(saved)
    path = tmp_path / "named.yaml"
    path.write_text(
        "extends: " + str(SCRIPTS / "configs" / "launch" / "base.yaml") + "\n"
        "log_dir: /tmp/umift-log-test\n"
    )
    assert launch.resolve(path)["log_dir"] == "/tmp/umift-log-test"


V4_FIELD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
SUBTLE_FIELD = (
    "/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/"
    "field_pca_r020/fixb_field.npz"
)
V1_CKPT = (
    "/mnt/data/umidata/ft/training_outputs/oct_v35_h4s_r1rel_local/latest_e200.ckpt"
)
V2_NOAUG = "/mnt/data/umidata/ft/training_outputs/r1rel_local_v2/latest.ckpt"
V2_AUG = "/mnt/data/umidata/ft/training_outputs/r1rel_local_v2_aug/latest.ckpt"
V2_AUG_E40 = (
    "/mnt/data/umidata/ft/training_outputs/r1rel_local_v2_aug/"
    "epoch=0040-val_loss=0.031.ckpt"
)


def test_dec01_still_has_no_start_pose():
    cfg = launch.resolve(DEC01)
    assert cfg["start_pose"] is None
    assert cfg["start_pose7"] is None


def test_bell_launches_use_the_trained_field():
    launch_dir = SCRIPTS / "configs" / "launch"
    v1 = launch.resolve(launch_dir / "r1rel_local_v1_bell.yaml")
    noaug = launch.resolve(launch_dir / "r1rel_local_v2_noaug_bell.yaml")
    aug = launch.resolve(launch_dir / "r1rel_local_v2_aug_bell.yaml")
    e40 = launch.resolve(launch_dir / "r1rel_local_v2_aug_e40_bell.yaml")
    assert v1["checkpoint"] == V1_CKPT
    assert v1["field"] == TRAIN_FIELD
    assert v1["mold_name"] == "training_stringer"
    assert noaug["checkpoint"] == V2_NOAUG
    assert aug["checkpoint"] == V2_AUG
    assert e40["checkpoint"] == V2_AUG_E40
    for cfg in (noaug, aug, e40):
        assert cfg["field"] == V4_FIELD
        assert cfg["mold_name"] == "training_stringer_v4"
        assert cfg["follow_omega_deg_s"] is None
    for cfg in (v1, noaug, aug, e40):
        assert cfg["start_pose7"] is None
        assert cfg["start_pose"].endswith("start_poses/bell_stringer.yaml")


def test_subtle_launches_use_the_blue_field():
    launch_dir = SCRIPTS / "configs" / "launch"
    rows = {
        "r1rel_local_v1_subtle.yaml": V1_CKPT,
        "r1rel_local_v2_noaug_subtle.yaml": V2_NOAUG,
        "r1rel_local_v2_aug_e40_subtle.yaml": V2_AUG_E40,
    }
    for name, ckpt in rows.items():
        cfg = launch.resolve(launch_dir / name)
        assert cfg["checkpoint"] == ckpt
        assert cfg["field"] == SUBTLE_FIELD
        assert cfg["mold_name"] == "subtle_stringer"
        assert cfg["extrinsics"].endswith(
            "layup_workcell_extrinsics_20261202_blue_eye.yaml"
        )
        assert cfg["start_pose7"] is None
        assert cfg["start_pose"].endswith("start_poses/subtle_stringer.yaml")


def test_dec01_values_and_field():
    cfg = launch.resolve(DEC01)
    assert cfg["field"] == TRAIN_FIELD
    assert cfg["clamp"]["lateral_mm"] == 1
    assert cfg["clamp"]["depth_mm"] == 100
    assert cfg["clamp"]["mode"] == "step"
    assert cfg["hist_stiffness"] is True
    assert cfg["exec_horizon"] == 6
    assert cfg["ensemble"] is True
    assert cfg["ensemble_decay_m"] == 0.01
    assert cfg["slow_down_factor"] == 2
    assert cfg["ffs_depth"] is False
    assert cfg["packer_incremental"] is False
    assert cfg["follow_seed_tcp"] is False
    assert cfg["extrinsics"].endswith("layup_workcell_extrinsics.yaml")
    saved = dict(os.environ)
    try:
        launch.apply(cfg)
        assert os.environ["UMIFT_MOLD_FIELD"] == TRAIN_FIELD
        assert os.environ["UMIFT_R1REL_LOCAL_FIELD"] == TRAIN_FIELD
        assert os.environ["UMIFT_R1REL_LOCAL"] == "1"
        assert os.environ["UMIFT_FFSA_DEPTH"] == "0"
        assert os.environ["UMIFT_VT_MAX_LATERAL_MM"] == "1"
        assert os.environ["UMIFT_VT_MAX_DEPTH_MM"] == "100"
        assert os.environ["UMIFT_HIST_STIFFNESS"] == "1"
        assert os.environ["UMIFT_FOLLOW_SEED_TCP"] == "0"
        from PyriteConfig.tasks.umift import umift_type_conversions as conv
        from surface.backends.hardware.r1rel_local import action21_postprocess_local

        assert conv.action21_postprocess is action21_postprocess_local
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_ffs_depth_without_depth_raises():
    cfg = launch.resolve(DEC01)
    cfg["ffs_depth"] = True
    with pytest.raises(RuntimeError, match="depth_0"):
        launch.reject_ffs_without_depth(cfg, {"obs": {}})


def test_decode_guard_60_deg():
    eye = np.eye(4)
    r = np.eye(3)
    n_ok = np.array([np.sin(np.deg2rad(59)), 0.0, np.cos(np.deg2rad(59))])
    angle = assert_decode_matches_clamp(r, np.zeros(3), eye, n_clamp_fixture=n_ok)
    assert angle < 60.0
    n_bad = np.array([np.sin(np.deg2rad(61)), 0.0, np.cos(np.deg2rad(61))])
    with pytest.raises(RuntimeError):
        assert_decode_matches_clamp(r, np.zeros(3), eye, n_clamp_fixture=n_bad)


class _InwardColumn:
    """Same query as a raw field, with column 2 already flipped inward."""

    orientation_z_inward = True

    def __init__(self, raw):
        self._raw = raw

    def query(self, p):
        out = dict(self._raw.query(p))
        frames = np.array(out["R"], dtype=np.float64, copy=True).reshape(-1, 3, 3)
        frames[:, :, 2] *= -1.0
        out["R"] = frames.reshape(np.asarray(out["R"]).shape)
        return out


def test_clamp_inward_normal_agrees_for_raw_and_inward_fields():
    from surface.field.fixb_field import FixBMoldField

    raw = FixBMoldField(
        Path(
            "/mnt/data/umidata/ft/mold_aware_datasets/"
            "stringer_v4_fixb/shared/fixb_field.npz"
        )
    )
    point = np.asarray(raw.vertices[1000], dtype=np.float64)
    assert np.allclose(
        clamp_inward_normal(raw, point),
        clamp_inward_normal(_InwardColumn(raw), point),
        atol=1e-6,
    )


def test_episode39_follow_z_matches_inward_normal():
    import zarr

    from surface.field.fixb_field import FixBMoldField

    field = FixBMoldField(
        Path(
            "/mnt/data/umidata/ft/mold_aware_datasets/"
            "stringer_v4_fixb/shared/fixb_field.npz"
        )
    )
    episode = zarr.open(
        "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/"
        "r1rel_local_v2_anchor/acp_replay_buffer.zarr",
        mode="r",
    )["data"]["episode_39"]
    pose = np.asarray(episode["ts_pose_fb_0"], dtype=np.float64)[::8, :3]
    follow_z = np.asarray(episode["mold_R_follow_0"], dtype=np.float64).reshape(-1, 3, 3)[::8, :, 2]
    inward = clamp_inward_normal(field, pose)
    follow_z = follow_z / np.linalg.norm(follow_z, axis=1, keepdims=True)
    dot = np.clip(np.sum(follow_z * inward, axis=1), -1.0, 1.0)
    median = float(np.median(np.degrees(np.arccos(dot))))
    assert median < 15.0


def test_empty_packer_seed_on_returns_tcp():
    os.environ["UMIFT_FOLLOW_SEED_TCP"] = "1"
    try:
        reset_online_carry()
        tcp = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        got = _lookup_follow(np.zeros(3), tcp)
        assert np.allclose(got, tcp)
    finally:
        os.environ.pop("UMIFT_FOLLOW_SEED_TCP", None)
        reset_online_carry()


def test_applied_scan_ply_is_the_resolved_registry_scan():
    cfg = launch.resolve(DEC01)
    saved = dict(os.environ)
    try:
        launch.stage_record(cfg)
        assert launch.applied_scan_ply() == (
            "/mnt/data/boeing/scans/scan_20261011_161311/merged.ply"
        )
        os.environ.pop("UMIFT_LAUNCH_RESOLVED", None)
        assert launch.applied_scan_ply() is None
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_write_launch_record(tmp_path):
    cfg = launch.resolve(DEC01)
    saved = dict(os.environ)
    try:
        launch.stage_record(cfg)
        dest = tmp_path / "run"
        launch.write_launch_record(dest)
        text = (dest / "launch_resolved.yaml").read_text()
        launch.write_launch_record(dest)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert (dest / "launch_resolved.yaml").read_text() == text
    meta = (dest / "launch_meta.json").read_text()
    assert "commit" in meta
    assert "dirty" in meta


def test_file_sha256_reads_in_chunks(tmp_path):
    payload = b"abc" * 100
    path = tmp_path / "blob"
    path.write_bytes(payload)
    assert launch.file_sha256(path, chunk_bytes=7) == hashlib.sha256(payload).hexdigest()


def test_two_episodes_one_run(tmp_path):
    import zarr

    cfg = launch.resolve(DEC01)
    saved = dict(os.environ)
    try:
        launch.stage_record(cfg)
        run = tmp_path / "run"
        first = launch.prepare_episode_log(run)
        record = (run / "launch_resolved.yaml").read_text()
        second = launch.prepare_episode_log(run)
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert first.name == "ep_000"
    assert second.name == "ep_001"
    assert not (first / "launch_resolved.yaml").exists()
    assert (run / "launch_resolved.yaml").read_text() == record
    (first / "cameras").mkdir()
    (first / "cameras" / "keep.txt").write_text("keep")
    (run / "note.txt").write_text("keep")
    zarr.open(store=zarr.DirectoryStore(str(first)), mode="w-")
    zarr.open(store=zarr.DirectoryStore(str(second)), mode="w-")
    assert (first / "cameras" / "keep.txt").read_text() == "keep"
    assert (run / "note.txt").read_text() == "keep"
    assert (run / "launch_resolved.yaml").read_text() == record
    (run / "ep_002").mkdir()
    (run / "ep_002" / "keep.txt").write_text("keep")
    third = launch.allocate_episode_dir(run)
    assert third.name == "ep_003"
    assert (run / "ep_002" / "keep.txt").read_text() == "keep"
    blocked = tmp_path / "not_a_dir"
    blocked.write_text("x")
    with pytest.raises(RuntimeError, match="overwrite"):
        launch.prepare_episode_log(blocked)


@pytest.mark.skipif(not Path(LOG_5845).is_dir(), reason="5845 log absent")
def test_replay_5845_matches_dec01():
    bad, _notes = launch.compare_log(launch.resolve(DEC01), LOG_5845)
    assert bad == []


@pytest.mark.skipif(not Path(LOG_8206).is_dir(), reason="8206 log absent")
def test_replay_8206_is_not_dec01():
    bad, _notes = launch.compare_log(launch.resolve(DEC01), LOG_8206)
    assert any("accum" in line or "lateral" in line for line in bad)


@pytest.mark.skipif(not Path(LOG_8206).is_dir(), reason="8206 log absent")
def test_replay_8206_matches_accum():
    cfg = launch.resolve(ACCUM)
    assert cfg["clamp"]["mode"] == "accum"
    assert cfg["clamp"]["lateral_mm"] is None
    assert cfg["clamp"]["accum_mm"] == 4
    bad, _notes = launch.compare_log(cfg, LOG_8206)
    assert bad == []
