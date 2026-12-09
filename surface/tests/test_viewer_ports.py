"""Port registry. Known overlaps are listed; a new shared port fails."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from surface.viewers.layout_lock import VIEWERS  # noqa: E402

PORTS = ROOT / "surface" / "viewers" / "ports.yaml"


def _ports_of(value):
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def test_registry_matches_viewers_and_known_conflicts():
    data = yaml.safe_load(PORTS.read_text())
    registered = data["viewers"]
    assert list(registered) == [meta["id"] for meta in VIEWERS]
    for meta in VIEWERS:
        assert registered[meta["id"]] == meta["port"]

    claimed = {}
    for meta in VIEWERS:
        for port in _ports_of(meta["port"]):
            claimed.setdefault(port, []).append(meta["id"])
    duplicates = {port: ids for port, ids in claimed.items() if len(ids) > 1}
    known = {item["port"]: item["viewers"] for item in data["known_conflicts"]}
    assert known == duplicates
