"""Protocol lock: the same version cannot change its eval set."""

import copy
from pathlib import Path

import numpy as np
import pytest

from surface.eval.openloop_lib import protocol_contact_metrics
from surface.eval.protocol import (
    ProtocolError,
    assert_can_append,
    horizon_limits,
    load_protocol,
    protocol_sha,
    read_results,
    score_episodes,
)

ROOT = Path("/mnt/data/umidata/ft/open_loop_exports")
IDENTITY = np.array([1, 0, 0, 0, 1, 0], dtype=np.float64)


def _action(n=2, h=4):
    action = np.zeros((n, h, 21), dtype=np.float64)
    action[..., 3:9] = IDENTITY
    return action


def test_press_is_stiffness_times_offset_length():
    pred = _action()
    label = _action()
    label[..., 9] = 0.01
    label[..., 18] = 1000.0
    pred[..., 9] = 0.03
    pred[..., 18] = 1000.0
    force = np.full((2, 4), 10.0)
    n_valid = np.array([4, 4])
    metrics = protocol_contact_metrics(pred, label, force, n_valid)
    # label press 10 N, pred press 30 N, on every step
    assert metrics["press_n"] == pytest.approx(20.0)
    assert metrics["xyz_mm"] == pytest.approx(0.0)
    assert metrics["vt_mm"] == pytest.approx(20.0)
    assert metrics["n_contact"] == 8


def test_executed_horizon_drops_later_steps():
    pred = _action(n=1, h=4)
    label = _action(n=1, h=4)
    pred[0, 3, 0] = 0.05
    force = np.full((1, 4), 10.0)
    n_valid = np.array([4])
    full = protocol_contact_metrics(pred, label, force, n_valid)
    head = protocol_contact_metrics(pred, label, force, n_valid, executed_steps=3)
    assert full["xyz_mm"] == pytest.approx(12.5)
    assert head["xyz_mm"] == pytest.approx(0.0)
    assert head["n_contact"] == 3


def test_eval_set_change_requires_a_version_bump():
    doc = load_protocol()
    row = {
        "ckpt": "/tmp/a.ckpt",
        "eval_set": "v5_val",
        "protocol_version": str(doc["protocol_version"]),
        "protocol_sha256": protocol_sha(doc),
    }
    changed = copy.deepcopy(doc)
    changed["eval_sets"]["v5_val"]["episodes"] = [1]
    with pytest.raises(ProtocolError, match="Bump protocol_version"):
        assert_can_append(changed, [row], "/tmp/b.ckpt", "v5_val")
    changed["protocol_version"] = int(doc["protocol_version"]) + 1
    assert_can_append(changed, [row], "/tmp/b.ckpt", "v5_val")


def test_v1_hash_matches_the_existing_rows():
    doc = load_protocol(version=1)
    rows = [row for row in read_results() if row["protocol_version"] == "1"]
    assert rows
    assert rows[0]["protocol_sha256"] == protocol_sha(doc)
    assert horizon_limits(doc) == [("valid", None)]


def test_subtle_heldout_is_a_version_2_eval_set():
    v1 = load_protocol(version=1)
    v2 = load_protocol(version=2)
    assert "subtle_heldout" not in v1["eval_sets"]
    episodes = v2["eval_sets"]["subtle_heldout"]["episodes"]
    assert episodes == [0, 1, 2, 3, 4, 5]


def test_v2_scores_the_full_chunk_and_the_first_six_steps():
    doc = load_protocol(version=2)
    assert horizon_limits(doc) == [("valid", None), ("exec6", 6)]
    full = score_episodes(ROOT / "v5_noaug_latest", doc, executed_steps=None)
    head = score_episodes(ROOT / "v5_noaug_latest", doc, executed_steps=6)
    assert full["n_contact"] == 28794
    assert head["n_contact"] < full["n_contact"]
    assert round(full["xyz_mm"], 2) == 61.21


def test_v5_latest_matches_tonights_table():
    doc = load_protocol(version=1)
    metrics = score_episodes(ROOT / "v5_noaug_latest", doc)
    assert metrics["n_contact"] == 28794
    assert round(metrics["xyz_mm"], 2) == 61.21
    assert round(metrics["rot_deg"], 2) == 10.58
    assert round(metrics["vt_mm"], 2) == 174.13
    assert round(metrics["stiffness"], 1) == 101.4
