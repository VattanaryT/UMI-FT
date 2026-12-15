"""Results csv append. Does not start the runner."""

from pathlib import Path

import numpy as np
import zarr

from surface.backends.hardware.results_table import COLUMNS, has_zarr, record_finished_episode


def _episode(root: Path, name: str, forces) -> Path:
    episode = root / name
    group = zarr.open(str(episode), mode="w")
    for index, force in enumerate(forces):
        horizon = group.create_group(f"horizon_{index}")
        horizon.create_group("obs_inference").create_dataset(
            "ts_pose_fb_0", data=np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float64)
        )
        horizon.create_group("action").create_dataset(
            "wrench", data=np.array([force, 0, 0, 0, 0, 0], dtype=np.float64)
        )
        horizon.attrs["guard"] = "normal 4.0 deg" if index else "REFUSED example"
    return episode


def test_skip_episode_without_zarr(tmp_path):
    empty = tmp_path / "ep_000"
    empty.mkdir()
    assert not has_zarr(empty)
    assert record_finished_episode(empty, {"results": {"auto_append": True}}, tmp_path / "out.csv") is None
    assert not (tmp_path / "out.csv").exists()


def test_append_schema_and_skip_a_second_copy(tmp_path):
    episode = _episode(tmp_path, "ep_001", [1.0, 10.0, 40.0])
    dest = tmp_path / "results.csv"
    cfg = {
        "run": "v2_noaug_bell",
        "checkpoint_sha256": "abcdef1234567890",
        "mold": "training_stringer_v4",
        "start_episode": "episode_39",
        "base_pose": "measured",
        "results": {"auto_append": True},
    }
    assert record_finished_episode(episode, cfg, dest) == dest
    assert record_finished_episode(episode, cfg, dest) == dest
    lines = dest.read_text().splitlines()
    assert lines[0].split(",") == list(COLUMNS)
    assert len(lines) == 2
    assert "abcdef123456" in lines[1]
    assert "66.7" in lines[1]
    assert "33.33" in lines[1]
    assert "40.0" in lines[1]


def test_dry_run_onset_is_not_applicable(tmp_path):
    episode = _episode(tmp_path / "dry" / "2026-12-15" / "run", "ep_000", [1.0, 12.0])
    zarr.open(str(episode), mode="a").attrs["dry_run"] = True
    dest = tmp_path / "results_dry.csv"
    record_finished_episode(
        episode,
        {"run": "v2_subtle_ft", "results": {"auto_append": True}, "mold": "subtle_stringer"},
        dest,
    )
    row = dest.read_text().splitlines()[1].split(",")
    header = dest.read_text().splitlines()[0].split(",")
    onset = dict(zip(header, row))
    assert onset["onset_sd_mm"] == "n/a"
    assert onset["onset_ang_deg"] == "n/a"
    assert onset["onset_pass"] == "n/a"


def test_auto_append_off_writes_nothing(tmp_path):
    episode = _episode(tmp_path, "ep_002", [3.0])
    dest = tmp_path / "results.csv"
    assert record_finished_episode(episode, {"results": {"auto_append": False}}, dest) is None
    assert not dest.exists()
