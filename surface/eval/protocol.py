"""Load the open-loop protocol and append comparable rows.

Scoring uses the arrays export_openloop.py already writes. This module does
not run a policy.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from surface.eval.openloop_lib import protocol_contact_metrics

HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "openloop_protocol.yaml"
RESULTS_PATH = HERE / "results" / "openloop.csv"
NORMALIZER_DIR = HERE.parent / "datasets" / "assets" / "normalizers"

COLUMNS = (
    "ckpt",
    "run_name",
    "epoch",
    "training_dataset",
    "git_commit",
    "protocol_version",
    "protocol_sha256",
    "eval_set",
    "xyz_mm",
    "rot_deg",
    "vt_mm",
    "stiffness",
    "press_n",
)


class ProtocolError(RuntimeError):
    pass


def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    doc = yaml.safe_load(path.read_text())
    if not isinstance(doc, dict) or "protocol_version" not in doc:
        raise ProtocolError(f"{path} has no protocol_version")
    if doc.get("scored_steps") not in ("valid", "executed"):
        raise ProtocolError("scored_steps must be valid or executed")
    if not doc.get("eval_sets"):
        raise ProtocolError("protocol has no eval sets")
    return doc


def protocol_sha(doc: dict) -> str:
    body = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def executed_limit(doc: dict) -> int | None:
    if doc["scored_steps"] == "executed":
        return int(doc["robot_executes"])
    return None


def score_episodes(directory: Path, doc: dict) -> dict:
    """Pool contact metrics across the episode npz files in one export."""
    paths = sorted(directory.glob("episode_*.npz"))
    if not paths:
        raise ProtocolError(f"no episode npz in {directory}")
    pred, label, force, n_valid = [], [], [], []
    for path in paths:
        blob = np.load(path)
        pred.append(np.asarray(blob["pred_action"], dtype=np.float64))
        label.append(np.asarray(blob["label_action"], dtype=np.float64))
        force.append(np.asarray(blob["force_n"], dtype=np.float64))
        n_valid.append(np.asarray(blob["n_valid"], dtype=np.int64))
    return protocol_contact_metrics(
        np.concatenate(pred, axis=0),
        np.concatenate(label, axis=0),
        np.concatenate(force, axis=0),
        np.concatenate(n_valid, axis=0),
        contact_n=float(doc["contact_force_n"]),
        executed_steps=executed_limit(doc),
    )


def read_results(path: Path = RESULTS_PATH) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def assert_can_append(doc: dict, rows: list[dict], ckpt: str, eval_set: str) -> str:
    """Refuse a scoring change that keeps the same protocol_version."""
    version = str(doc["protocol_version"])
    digest = protocol_sha(doc)
    same = [row for row in rows if row["protocol_version"] == version]
    if same and same[0]["protocol_sha256"] != digest:
        raise ProtocolError(
            f"protocol_version {version} already has rows, and the protocol "
            "file no longer matches them. Bump protocol_version before changing "
            "the eval set or any other scoring rule."
        )
    for row in same:
        if row["protocol_sha256"] != digest:
            raise ProtocolError(f"protocol_version {version} has mixed hashes")
    key = (str(ckpt), eval_set, version)
    for row in rows:
        have = (row["ckpt"], row["eval_set"], row["protocol_version"])
        if have == key:
            raise ProtocolError(f"row already exists for {ckpt} {eval_set} version {version}")
    return digest


def write_results(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in COLUMNS})


def format_metrics(metrics: dict) -> dict:
    return {
        "xyz_mm": f"{metrics['xyz_mm']:.2f}",
        "rot_deg": f"{metrics['rot_deg']:.2f}",
        "vt_mm": f"{metrics['vt_mm']:.2f}",
        "stiffness": f"{metrics['stiffness']:.1f}",
        "press_n": f"{metrics['press_n']:.2f}",
    }
