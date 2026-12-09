"""Every path and sha in datasets/registry.yaml is on disk."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

REGISTRY = Path(__file__).resolve().parents[1] / "datasets" / "registry.yaml"
PATH_KEYS = (
    "path",
    "field",
    "smooth_frames",
    "extrinsics",
    "normalizer",
    "long_dt",
    "episode_filter",
    "scan_ply",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_new_outputs_stay_under_outputs_root():
    doc = yaml.safe_load(REGISTRY.read_text())
    root = Path(doc["outputs_root"])
    held = [Path(item["path"]) for item in doc["existing"]]
    for row in doc["datasets"]:
        if row.get("existing"):
            continue
        path = Path(row["path"])
        if any(path == old or old in path.parents for old in held):
            continue
        assert path == root or root in path.parents, row["name"]


def test_registry_paths_and_shas_resolve():
    doc = yaml.safe_load(REGISTRY.read_text())
    rows = list(doc["datasets"]) + list(doc.get("molds") or [])
    assert doc["datasets"], "registry has no datasets"
    for row in rows:
        name = row["name"]
        for key in PATH_KEYS:
            value = row.get(key)
            if not value:
                continue
            path = Path(value)
            assert path.exists(), f"{name} {key} missing: {path}"
            sha_key = f"{key}_sha"
            if key == "path":
                sha_key = "path_sha"
            expected = row.get(sha_key)
            if not expected:
                continue
            assert path.is_file(), f"{name} {key} is not a file, so its sha cannot be checked"
            assert _sha256(path) == expected, f"{name} {sha_key} mismatch"
