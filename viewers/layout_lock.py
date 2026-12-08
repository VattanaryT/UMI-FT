"""Load the locked viewer spec and compare it to a live layout.

Viewer metadata and layouts live in layout_spec.yaml. Reading a source file
is viewers.layout_extract.
"""

from __future__ import annotations

from pathlib import Path

import yaml

try:
    from viewers.layout_extract import layout_of, module_constant, page_text
except ImportError:  # python viewers/layout_lock.py
    from layout_extract import layout_of, module_constant, page_text

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "viewers" / "layout_spec.yaml"
_HEADER = "# Locked viewer layouts. Add traces inside a panel; do not change this file without Vat.\n"


def load_viewers(doc=None):
    if doc is None:
        doc = yaml.safe_load(SPEC.read_text())
    return tuple(
        {"id": vid, **{key: value for key, value in rec.items() if key != "layout"}}
        for vid, rec in doc["viewers"].items()
    )


VIEWERS = load_viewers()


def diff(spec, live, path: str = "") -> list:
    if isinstance(spec, dict):
        if not isinstance(live, dict):
            return [f"{path}: expected a mapping"]
        out = []
        if set(spec) != set(live):
            out.append(f"{path}: keys differ {sorted(set(spec) ^ set(live))}")
        for key in spec:
            if key not in live:
                continue
            if key in {"traces", "scene"}:
                if not _subseq(spec[key], live[key]):
                    out.append(f"{path}{key}: trace layout changed")
            else:
                out.extend(diff(spec[key], live[key], f"{path}{key}."))
        return out
    if isinstance(spec, list):
        if not isinstance(live, list) or len(spec) != len(live):
            return [f"{path}: length {len(spec) if isinstance(spec, list) else '?'} vs {len(live) if isinstance(live, list) else type(live).__name__}"]
        out = []
        for i, (left, right) in enumerate(zip(spec, live)):
            out.extend(diff(left, right, f"{path}[{i}]."))
        return out
    if spec != live:
        return [f"{path}: {spec!r} != {live!r}"]
    return []


def _subseq(need, got) -> bool:
    if not isinstance(need, list) or not isinstance(got, list):
        return False
    i = 0
    for item in got:
        if i < len(need) and _trace_eq(need[i], item):
            i += 1
    return i == len(need)


def _trace_eq(need, got) -> bool:
    if not isinstance(got, dict):
        return False
    return all(got.get(key) == value for key, value in need.items())


def build_mpl(panels: list):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure()
    built = []
    for panel in panels:
        args = panel.get("args") or []
        if len(args) >= 3 and all(isinstance(n, int) for n in args[:3]):
            kwargs = {}
            if panel.get("projection"):
                kwargs["projection"] = panel["projection"]
            ax = fig.add_subplot(*args[:3], **kwargs)
            if panel.get("ylabel"):
                ax.set_ylabel(panel["ylabel"])
            if panel.get("xlabel"):
                ax.set_xlabel(panel["xlabel"])
            if panel.get("title"):
                ax.set_title(panel["title"])
            built.append(ax)
    return fig, built


def build_plotly(fig_spec: dict):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    grid = fig_spec.get("grid") or {}
    kwargs = {}
    if isinstance(grid.get("rows"), int) and isinstance(grid.get("cols"), int):
        kwargs["rows"] = grid["rows"]
        kwargs["cols"] = grid["cols"]
        titles = grid.get("subplot_titles")
        if isinstance(titles, list) and all(isinstance(t, str) for t in titles):
            kwargs["subplot_titles"] = titles
        specs = grid.get("specs")
        if isinstance(specs, list):
            kwargs["specs"] = specs
        return make_subplots(**kwargs)
    fig = go.Figure()
    scene = {}
    for axis in fig_spec.get("axes") or []:
        if axis["id"].endswith("axis_title"):
            scene[axis["id"]] = axis["title"]
    if scene:
        fig.update_layout(scene=scene)
    return fig


def main() -> None:
    doc = yaml.safe_load(SPEC.read_text())
    for meta in VIEWERS:
        doc["viewers"][meta["id"]]["layout"] = layout_of(meta)
        print(f"{meta['id']}: kind={meta['kind']}")
    SPEC.write_text(_HEADER + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120))
    print(SPEC)


if __name__ == "__main__":
    main()
