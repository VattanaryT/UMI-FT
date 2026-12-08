"""Viewer layout lock. Offline. No browser and no server.

A new trace in an existing panel matches. Changing panels, axes, or the
type/mode of a locked trace does not.

view_smooth_frame is not fixed. Import raises because its anchor still expects
view_oct's r1rel plot to end at `dR deg` + `];`. view_oct now continues with
.concat(labelStages(...)). The snapshot records that failure.
"""

from __future__ import annotations

import copy
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from viewers.layout_lock import (  # noqa: E402
    SPEC,
    VIEWERS,
    build_mpl,
    build_plotly,
    diff,
    layout_of,
    module_constant,
    page_text,
)

import yaml  # noqa: E402


def _spec():
    return yaml.safe_load(SPEC.read_text())["viewers"]


def test_every_viewer_matches_spec():
    spec = _spec()
    assert list(spec) == [meta["id"] for meta in VIEWERS]
    mismatches = []
    for meta in VIEWERS:
        rec = spec[meta["id"]]
        for key in ("file", "entry", "port", "shows", "kind"):
            if rec[key] != meta[key]:
                mismatches.append(f"{meta['id']} {key}")
        mismatches.extend(f"{meta['id']} {item}" for item in diff(rec["layout"], layout_of(meta)))
    assert mismatches == []


def test_added_trace_inside_panel_passes():
    spec = _spec()["view_oct"]["layout"]
    live = copy.deepcopy(spec)
    live["traces"].append(
        {"name": "extra series", "type": "scatter", "mode": "lines", "where": "plots", "axis": "y", "dash": None}
    )
    assert diff(spec, live) == []


def test_range_inputs_are_locked():
    spec = _spec()
    assert spec["view_oct"]["layout"]["ranges"] == [{"id": "ep"}, {"id": "time"}]
    assert spec["dataset_viewer"]["layout"]["page"]["ranges"] == [{"id": "time"}]
    assert spec["eval_viewer"]["layout"]["page"]["ranges"] == [{"id": "time"}]
    dropped = copy.deepcopy(spec["dataset_viewer"]["layout"])
    dropped["page"]["ranges"] = []
    assert diff(spec["dataset_viewer"]["layout"], dropped)
    renamed = copy.deepcopy(spec["eval_viewer"]["layout"])
    renamed["page"]["ranges"][0]["id"] = "scrub"
    assert diff(spec["eval_viewer"]["layout"], renamed)


def test_layout_and_format_changes_fail():
    spec = _spec()["view_oct"]["layout"]
    reordered = copy.deepcopy(spec)
    reordered["panels"][0], reordered["panels"][1] = reordered["panels"][1], reordered["panels"][0]
    assert diff(spec, reordered)

    retitled = copy.deepcopy(spec)
    retitled["axes"][3]["titles"] = ["not the force axis"]
    assert diff(spec, retitled)

    restyled = copy.deepcopy(spec)
    v1 = next(trace for trace in restyled["traces"] if trace["name"] == "v1")
    v1["mode"] = "markers"
    assert diff(spec, restyled)


def test_pages_and_figures_build_offline():
    spec = _spec()
    for meta in VIEWERS:
        if meta["kind"] in {"html", "html_fn"}:
            _assert_page(page_text(meta), spec[meta["id"]]["layout"]["panels"])
        layout = spec[meta["id"]]["layout"]
        page = layout.get("page") if isinstance(layout, dict) else None
        if isinstance(page, dict):
            _assert_page(page_text(meta), page["panels"])
        for fig in layout.get("figures") or []:
            built = build_plotly(fig)
            assert built is not None
        mpl = layout.get("mpl") or []
        figure, axes = build_mpl(mpl)
        labels = [(ax.get_ylabel() or None) for ax in axes]
        expect = [panel.get("ylabel") for panel in mpl if len(panel.get("args") or []) >= 3 and all(isinstance(n, int) for n in panel["args"][:3])]
        assert labels == expect
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_smooth_frame_stays_unbuilt():
    meta = next(item for item in VIEWERS if item["id"] == "view_smooth_frame")
    err = layout_of(meta)
    assert err["blocked"] is True
    assert err["error_type"] == "RuntimeError"
    page = module_constant(ROOT / "UMIFT_Data/surface_frames_scripts/view_oct.py", "PAGE")
    stale = 'line(d.sig_t, d.dang, "dR deg", "#f4d03f", "x3")\n    ];'
    assert stale not in page
    assert 'labelStages(d, "x")' in page
    assert 'labelStages(d, "x3")' in page


def _assert_page(page: str, panels: list) -> None:
    import re

    doc = re.sub(r"<script\b[^>]*>.*?</script>", "", page, flags=re.I | re.S)
    found = []

    class Parser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag in {"div", "figure", "img", "table", "section", "canvas", "video", "main", "header"} and (
                "id" in values or tag == "video"
            ):
                found.append({"tag": tag, "id": values.get("id")})

    Parser().feed(doc)
    assert found == panels
