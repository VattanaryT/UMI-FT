"""Viewer readout helpers. Does not open a port or a mesh."""

import json
from pathlib import Path

import numpy as np

from surface.viewers.rollout_check import (
    MOLD_YAML,
    _log_onset,
    arrow_samples,
    format_launch,
    guard_status,
    is_dry_episode,
    plot_arrays,
    preset_from_yaml,
    refusal_count,
    rolling,
)


def test_dropdown_names_load_the_mold_yamls():
    bell = preset_from_yaml("bell")
    subtle = preset_from_yaml("subtle")
    thin = preset_from_yaml("thin")
    assert bell["yaml"].name == f"{MOLD_YAML['bell']}.yaml"
    assert "stringer_v4_fixb" in bell["field"]
    assert bell["extrinsics"].endswith("layup_workcell_extrinsics.yaml")
    assert subtle["yaml"].name == "subtle_stringer.yaml"
    assert "blue_stringer" in subtle["field"]
    assert thin["yaml"].name == "thin_stringer_cad.yaml"
    assert thin["field"].endswith("curved_thin_v5/fixb_field.npz")
    assert thin["extrinsics"].endswith("layup_workcell_extrinsics.yaml")
    assert thin["cad"] is None


def test_arrow_samples_reach_a_coarsely_meshed_span():
    fine = []
    for i in range(40):
        x = i * 0.002
        fine.append([[x, 0, 0], [x + 0.002, 0, 0], [x, 0.002, 0]])
    fine.append([[0.2, 0, 0], [1.0, 0, 0], [0.2, 0.05, 0]])
    faces = []
    verts = []
    for tri in fine:
        base = len(verts)
        verts.extend(tri)
        faces.append([base, base + 1, base + 2])
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces)
    frames = np.zeros((len(verts), 3, 3))
    frames[:, :, 2] = (0.0, 0.0, 1.0)
    centers, _normal = arrow_samples(verts, faces, frames)
    assert centers[:, 0].max() > 0.4
    assert centers[:, 0].min() < 0.05


def test_dry_run_onset_is_not_a_color(tmp_path, capsys):
    text = _log_onset(None, tmp_path, "ep_000", [], dry=True)
    assert text.strip() == "onset n/a"
    assert "RED" not in capsys.readouterr().out
    assert list(tmp_path.glob("*onset*")) == []
    assert is_dry_episode(Path("/mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_subtle_ft/ep_002"))
    assert not is_dry_episode(Path("/mnt/data/umidata/ft/vtevy/rollouts/2026-12-15/v2_subtle_ft/ep_000"))


def test_rolling_window_is_twenty_seconds():
    rows = [{"i": i, "t": float(i), "force": float(i)} for i in range(30)]
    got = rolling(rows, rows[-1])
    assert [row["t"] for row in got] == [float(t) for t in range(9, 30)]
    t, y = plot_arrays(got, "force")
    assert t[-1] == 0.0
    assert t[0] == -20.0
    assert y[-1] == 29.0


def test_refusal_count_reads_the_log_not_every_guard(tmp_path):
    episode = tmp_path / "ep_000"
    episode.mkdir()
    (episode / "safety_aborts.jsonl").write_text(
        json.dumps(
            {"trigger": "clamp_refusal", "horizon": 52, "angle_deg": 87.4, "field_type": "raw"}
        )
        + "\n"
    )
    rows = [{"i": 52, "guard": "HELD 87.4 deg"}, {"i": 53, "guard": "normal 0.0 deg"}]
    assert refusal_count(episode, rows) == 1
    assert guard_status(rows[0], episode) == "HELD 87.4 deg"
    assert guard_status({"i": 53, "guard": ""}, episode) == "sent"


def test_launch_text_matches_the_resolved_yaml(tmp_path):
    run = tmp_path / "v2_subtle_ft"
    episode = run / "ep_002"
    episode.mkdir(parents=True)
    (run / "launch_resolved.yaml").write_text(
        "checkpoint: /ckpt\ncheckpoint_sha256: abc\nnormalizer_sha256: def\nmold: subtle_stringer\n"
    )
    from surface.viewers.rollout_check import launch_record

    info = launch_record(episode)
    text = format_launch(info)
    assert "yaml" in text and "launch_resolved.yaml" in text
    assert "ckpt sha abc" in text
    assert "normalizer sha def" in text
    assert "mold subtle_stringer" in text
    assert str(episode) in text
