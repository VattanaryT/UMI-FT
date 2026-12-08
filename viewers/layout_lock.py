"""Offline layout fingerprints for the layup viewers.

The checked-in spec is the lock. Rebuilding a page or figure and comparing:
panels, buttons, range inputs, axes, and widget order are exact. A new trace
in an existing panel still matches. Renaming, reordering, or retyping a locked
trace does not.

view_smooth_frame is not laid out here. Importing it raises. See its spec entry.
"""

from __future__ import annotations

import ast
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "viewers" / "layout_spec.yaml"

# kind: html | blocked | py | alias
VIEWERS = (
    {
        "id": "view_oct",
        "kind": "html",
        "file": "UMIFT_Data/surface_frames_scripts/view_oct.py",
        "attr": "PAGE",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_oct.py [--blue]",
        "port": 8765,
        "shows": "October stringer_v3.5 dataset. Modes r1rel, r4, r4vt. Wrist image, mold/TCP 3D, force and label time series.",
    },
    {
        "id": "view_smooth_frame",
        "kind": "blocked",
        "file": "UMIFT_Data/surface_frames_scripts/view_smooth_frame.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_smooth_frame.py",
        "port": 8767,
        "shows": "view_oct plus smooth, track, dof, and track-clean dataset modes. Page is not built.",
        "error_type": "RuntimeError",
        "error_contains": 'view_oct page has no \'      line(d.sig_t, d.dang, "dR deg", "#f4d03f", "x3")\\n    ];\'',
    },
    {
        "id": "view_oct_episode",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/view_oct_episode.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_oct_episode.py",
        "port": None,
        "shows": "One October demo: wrist and center stills, time slider, tool xyz, speed, distance, force, tag-visible.",
        "html_assign": "page",
    },
    {
        "id": "view_openloop",
        "kind": "html",
        "file": "UMIFT_Data/surface_frames_scripts/view_openloop.py",
        "attr": "PAGE",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_openloop.py --export <dir> --mesh <fixb_field.npz>",
        "port": 8766,
        "shows": "Open-loop export vs labels. Episode and checkpoint selectors, region and geometry toggles, 3D path, time series, optional heading-tilt plots.",
    },
    {
        "id": "plot_open_loop_vs_expert_3d",
        "kind": "py",
        "file": "PyriteEnvSuites/scripts/plot_open_loop_vs_expert_3d.py",
        "entry": "python PyriteEnvSuites/scripts/plot_open_loop_vs_expert_3d.py",
        "port": 8000,
        "shows": "Open-loop expert vs policy 3D. Nominal and virtual paths, query markers, action arrows, tip triads. Optional static server on 8000.",
    },
    {
        "id": "mold_aware_open_loop_overlay_3d",
        "kind": "py",
        "file": "PyriteEnvSuites/scripts/mold_aware_open_loop_overlay_3d.py",
        "entry": "python PyriteEnvSuites/scripts/mold_aware_open_loop_overlay_3d.py --episode episode_38",
        "port": None,
        "shows": "One 3D scene. Mold cloud, one path per mold-aware run colored by signed distance, expert tool and expert virtual target.",
    },
    {
        "id": "scanner_fixb_posttrain_eval",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/scanner_fixb_posttrain_eval.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/scanner_fixb_posttrain_eval.py",
        "port": None,
        "shows": "Scanner Fix B open-loop eval figures: summary bars, per-episode 3D chunk viewer, curvature scatter, loss panels.",
    },
    {
        "id": "fixb_r4_deltaR_viz",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/fixb_r4_deltaR_viz.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/fixb_r4_deltaR_viz.py",
        "port": None,
        "shows": "r4 delta-R. Three rows of mold path (3D) and tilt/twist (xy), field and tool triads.",
    },
    {
        "id": "fixb_pretrain_scrubber",
        "kind": "html",
        "file": "UMIFT_Data/surface_frames_scripts/fixb_pretrain_scrubber.py",
        "attr": "HTML",
        "entry": "python UMIFT_Data/surface_frames_scripts/fixb_pretrain_scrubber.py",
        "port": None,
        "shows": "Fix B dataset scrubber HTML. Episode transport, frame select, 3D scene, wrist image, r1/r2 path and rate plots, timeline, strokes, label-vs-n.",
    },
    {
        "id": "view_rollout",
        "kind": "html",
        "file": "UMIFT_Data/surface_frames_scripts/view_rollout.py",
        "attr": "PAGE",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_rollout.py",
        "port": [8810, 8811, 8812],
        "shows": "Hardware closed-loop replay. Rollout select, horizon scrub, 3D view, foot, twist, commanded delta-n, force, pipeline plots, wrist and center images.",
    },
    {
        "id": "view_r1rel_today",
        "kind": "html",
        "file": "UMIFT_Data/surface_frames_scripts/view_r1rel_today.py",
        "attr": "PAGE",
        "entry": "python UMIFT_Data/surface_frames_scripts/view_r1rel_today.py [r1rel_today_viewer.json]",
        "port": None,
        "shows": "Hardware r1rel-local rollouts. Port comes from the JSON config. TCP on the mold, gap, VT depth, force, stiffness, face angle, spike compare.",
    },
    {
        "id": "plot_inference_episode",
        "kind": "py",
        "file": "PyriteEnvSuites/scripts/plot_inference_episode.py",
        "entry": "python PyriteEnvSuites/scripts/plot_inference_episode.py",
        "port": None,
        "shows": "Hardware episode. Policy RGB, depth, center camera, 3D trajectory, pose, force, stiffness, torque.",
    },
    {
        "id": "plot_rollout_quick",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/plot_rollout_quick.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/plot_rollout_quick.py <control_log>",
        "port": None,
        "shows": "One control log. 2x2: force, commanded delta-n, v1/v2, foot on the mold.",
    },
    {
        "id": "serve_8812_lift_deploy",
        "kind": "py",
        "file": "closedloop_sim/serve_8812_lift_deploy.py",
        "entry": "python closedloop_sim/serve_8812_lift_deploy.py",
        "port": 8812,
        "shows": "Best lift-release trace. Three stacked plots: delta-n mm, clearance mm, absolute F·n. Viser markdown plus the plotly figure.",
    },
    {
        "id": "rollout_view",
        "kind": "html",
        "file": "closedloop_sim/rollout_view.py",
        "attr": "_PAGE",
        "entry": "python -c 'import closedloop_sim.rollout_view'",
        "port": 8810,
        "shows": "One closed-loop sim rollout. Single 3D panel: mold, demo path, sim path colored by force norm, normal cones.",
    },
    {
        "id": "robot_viz",
        "kind": "html_fn",
        "file": "closedloop_sim/robot_viz.py",
        "fn": "_html",
        "entry": "MUJOCO_GL=egl python closedloop_sim/robot_viz.py",
        "port": 8810,
        "shows": "IK preview HTML next to the mp4. Video plus one 3D panel. Arm sticks are unnamed; the TCP path is named.",
    },
    {
        "id": "scene_view",
        "kind": "py",
        "file": "closedloop_sim/scene_view.py",
        "entry": "MUJOCO_GL=egl python closedloop_sim/scene_view.py",
        "port": 8811,
        "shows": "Viser geodude scene. Fixb and thin molds, arm, table, chamfer. Dropdown and checkboxes for rollout, play, scrub, demo, policy, force coloring, tool normal.",
    },
    {
        "id": "scene_view_abc",
        "kind": "alias",
        "file": "closedloop_sim/scene_view_abc.py",
        "of": "scene_view",
        "entry": "python closedloop_sim/scene_view_abc.py",
        "port": 8812,
        "shows": "scene_view for the checkpoint rollouts. Same panels. Port 8812.",
        "source_has": ["scene_view.PORT = 8812", "scene_view.main()"],
    },
    {
        "id": "playback",
        "kind": "py",
        "file": "closedloop_sim/playback.py",
        "entry": "imported by a viser page; no server of its own",
        "port": None,
        "shows": "Closed-loop overlay on an existing viser page. Demo and rollout paths, tool frame, virtual target, force arrow. Run dropdown, time slider, reload.",
    },
    {
        "id": "mold_calib_viser",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/mold_calib_viser.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/mold_calib_viser.py --mold train --points <yaml>",
        "port": 8081,
        "shows": "Calibration. Record mode: guide, status, Record touch, Undo. Verify mode: translation checkbox, fixture nudges, save, touch readout. Live TCP, no robot command.",
    },
    {
        "id": "mold_calib_manual_view",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/mold_calib_manual_view.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/mold_calib_manual_view.py",
        "port": 8081,
        "shows": "Calibration. Sliders move the scan mesh against recorded touches: x/y/z mm and roll/pitch/yaw. RMS readout and save.",
    },
    {
        "id": "mold_calib_icp_view",
        "kind": "py",
        "file": "UMIFT_Data/surface_frames_scripts/mold_calib_icp_view.py",
        "entry": "python UMIFT_Data/surface_frames_scripts/mold_calib_icp_view.py",
        "port": 8082,
        "shows": "Calibration. Scan mesh moved onto TCP touches, one sphere and label per touch, fixture frame. No GUI sliders.",
    },
    {
        "id": "dataset_viewer",
        "kind": "py",
        "file": "viewers/dataset_viewer.py",
        "html_assign": "page",
        "entry": "python viewers/dataset_viewer.py",
        "port": 8770,
        "shows": "Dataset. Modes r1rel, r4, r4vt, smooth, track, dof, track-clean, episode, and scrub. Wrist, mold/TCP 3D, force and label series, episode stills, scrubber.",
    },
    {
        "id": "eval_viewer",
        "kind": "py",
        "file": "viewers/eval_viewer.py",
        "html_assign": "page",
        "entry": "python viewers/eval_viewer.py",
        "port": 8771,
        "shows": "Eval. Source open-loop, hardware rollout, or sim. Mold 3D, demo versus policy, force, stiffness, delta-n, and wrist.",
    },
    {
        "id": "calibration_viewer",
        "kind": "py",
        "file": "viewers/calibration_viewer.py",
        "entry": "python viewers/calibration_viewer.py",
        "port": 8083,
        "shows": "Calibration. Modes record, verify, manual, and ICP. Does not command the robot.",
    },
    {
        "id": "plots",
        "kind": "py",
        "file": "viewers/plots.py",
        "entry": "import viewers.plots",
        "port": None,
        "shows": "Offline figures for open-loop 3D, overlay, scanner summary, r4 delta-R, inference episode, and rollout quick. Not a server.",
    },
)

TRACE_CTORS = {"Scatter", "Scatter3d", "Image", "Bar", "Cone", "Heatmap", "Mesh3d", "Surface"}
WIDGETS = {"add_markdown", "add_button", "add_slider", "add_checkbox", "add_dropdown", "add_plotly", "add_number"}
SCENE = {
    "add_mesh_trimesh",
    "add_point_cloud",
    "add_line_segments",
    "add_frame",
    "add_icosphere",
    "add_label",
    "add_spline",
}
_SKIP_CALLS = {
    "if", "for", "while", "switch", "catch", "function", "return", "typeof", "new",
    "await", "Math", "JSON", "Object", "Array", "Number", "String", "document",
    "console", "Plotly", "fetch",
}


def _balanced(text: str, open_at: int, pair=("(", ")")):
    left, right = pair
    depth = 0
    i = open_at
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'`":
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == q:
                    break
                i += 1
        elif ch == left:
            depth += 1
        elif ch == right:
            depth -= 1
            if depth == 0:
                return text[open_at : i + 1]
        i += 1
    raise ValueError("unbalanced")


def _consts(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_consts(elt) for elt in node.elts]
    if isinstance(node, ast.Dict):
        return {_consts(k): _consts(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    raise ValueError


def _static_name(node, env):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                parts.append(str(part.value))
            elif isinstance(part, ast.FormattedValue):
                if isinstance(part.value, ast.Name) and isinstance(env.get(part.value.id), str):
                    parts.append(env[part.value.id])
                else:
                    parts.append("{" + ast.unparse(part.value) + "}")
            else:
                return None
        return "".join(parts)
    if isinstance(node, ast.Name) and isinstance(env.get(node.id), str):
        return env[node.id]
    return None


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _kw(node: ast.Call, name: str):
    for key in node.keywords:
        if key.arg == name:
            return key.value
    return None


class _PyLayout(ast.NodeVisitor):
    def __init__(self):
        self.figs = []
        self.mpl = []
        self.groups = []
        self._group = None
        self._fig = None
        self._where = None
        self._env = {}
        self._locals = {}
        self._top = set()
        self._depth = 0
        self._axes = {}
        self._mod = {}

    def push_group(self, name):
        self._group = {"fn": name, "widgets": [], "scene": []}
        self.groups.append(self._group)

    def visit_Module(self, node):
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                try:
                    self._mod[stmt.targets[0].id] = _consts(stmt.value)
                except ValueError:
                    pass
        self._env = {}
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef):
                self.visit_FunctionDef(stmt)
        return

    def visit_FunctionDef(self, node):
        self._locals[node.name] = node
        if self._depth:
            return
        self._top.add(node.name)
        saved_env, saved_loc, saved_group = self._env, dict(self._locals), self._group
        self._env = dict(self._mod)
        for arg in node.args.args:
            self._env.pop(arg.arg, None)
        self._depth = 1
        self.push_group(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._depth = 0
        self._env, self._locals, self._group = saved_env, saved_loc, saved_group
        if not self.groups[-1]["widgets"] and not self.groups[-1]["scene"]:
            self.groups.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node):
        self.visit(node.value)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = _static_name(node.value, self._env)
            if isinstance(name, str):
                self._env[node.targets[0].id] = name
            if self._axes.get("_last_name") == id(node.value):
                self._axes[node.targets[0].id] = self._axes["_last"]
        return

    def visit_For(self, node):
        envs = self._iter_envs(node)
        if envs is None:
            self.generic_visit(node)
            return
        for extra in envs:
            saved = self._env
            self._env = {**self._env, **extra}
            for stmt in node.body:
                self.visit(stmt)
            self._env = saved

    def _iter_envs(self, node):
        target = node.target
        seq = self._seq(node.iter)
        if seq is None or not seq or len(seq) > 8:
            return None
        if isinstance(target, ast.Name):
            return [{target.id: item if not isinstance(item, tuple) else str(item)} for item in seq]
        if isinstance(target, ast.Tuple) and all(isinstance(elt, ast.Name) for elt in target.elts):
            out = []
            for item in seq:
                if not isinstance(item, (tuple, list)) or len(item) != len(target.elts):
                    return None
                out.append({elt.id: val if isinstance(val, str) else "" for elt, val in zip(target.elts, item)})
            return out
        return None

    def _seq(self, node):
        if isinstance(node, ast.Call) and _call_name(node) == "enumerate" and node.args:
            inner = self._seq(node.args[0])
            if inner is None:
                return None
            return tuple((i, item) if not isinstance(item, tuple) else (i, *item) for i, item in enumerate(inner))
        if isinstance(node, ast.Call) and _call_name(node) == "range" and len(node.args) == 1:
            try:
                n = _consts(node.args[0])
            except ValueError:
                return None
            if isinstance(n, int) and 0 < n <= 8:
                return tuple(range(n))
            return None
        if isinstance(node, ast.Name) and isinstance(self._mod.get(node.id), (list, tuple)):
            return tuple(self._mod[node.id])
        if isinstance(node, (ast.List, ast.Tuple)):
            vals = []
            for elt in node.elts:
                try:
                    vals.append(_consts(elt))
                    continue
                except ValueError:
                    pass
                if isinstance(elt, ast.Tuple):
                    row = []
                    for piece in elt.elts:
                        got = _static_name(piece, self._env)
                        if got is None:
                            try:
                                got = _consts(piece)
                            except ValueError:
                                got = "{" + ast.unparse(piece) + "}"
                        row.append(got if isinstance(got, str) else str(got))
                    vals.append(tuple(row))
                else:
                    got = _static_name(elt, self._env)
                    if got is None:
                        return None
                    vals.append(got)
            return tuple(vals)
        return None

    def visit_Call(self, node):
        name = _call_name(node)
        if name in TRACE_CTORS:
            self._trace(node)
            return
        if name == "make_subplots":
            self._figure(node)
            return
        if name == "add_trace":
            row = col = 1
            try:
                if _kw(node, "row") is not None:
                    row = _consts(_kw(node, "row"))
                if _kw(node, "col") is not None:
                    col = _consts(_kw(node, "col"))
            except ValueError:
                row = col = 1
            saved = self._where
            self._where = f"r{row}c{col}"
            for arg in node.args:
                self.visit(arg)
            self._where = saved
            return
        if name == "add_subplot":
            self._mpl_axes(node)
            self._axes["_last_name"] = id(node)
            return
        if name == "subplots":
            self._mpl_grid(node)
            return
        if name in ("set_ylabel", "set_xlabel", "set_title", "plot", "scatter", "bar"):
            self._mpl_style(node)
            return
        if name in WIDGETS:
            self._widget(node)
            return
        if name in SCENE:
            self._scene(node)
            return
        if name in self._locals and name not in self._top and self._depth:
            self._inline(node)
            return
        self.generic_visit(node)

    def _inline(self, node):
        fn = self._locals[_call_name(node)]
        saved = self._env
        env = dict(self._env)
        slots = list(fn.args.args)
        for slot, arg in zip(slots, node.args):
            got = _static_name(arg, saved)
            if isinstance(got, str):
                env[slot.arg] = got
            else:
                env.pop(slot.arg, None)
        self._env = env
        for stmt in fn.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._locals[stmt.name] = stmt
                continue
            self.visit(stmt)
        self._env = saved

    def _figure(self, node):
        grid = {}
        for key in node.keywords:
            if key.arg is None:
                continue
            try:
                grid[key.arg] = _consts(key.value)
            except ValueError:
                grid[key.arg] = ast.unparse(key.value)
        axes = []
        self._fig = {"grid": grid, "axes": axes, "traces": []}
        self.figs.append(self._fig)

    def _trace(self, node):
        if self._fig is None:
            self._figure(ast.Call(func=ast.Name(id="Figure"), args=[], keywords=[]))
            self._fig["grid"] = {}
        name = _kw(node, "name")
        mode = _kw(node, "mode")
        self._fig["traces"].append(
            {
                "name": _static_name(name, self._env) if name is not None else "",
                "type": _plotly_type(_call_name(node)),
                "mode": _consts(mode) if mode is not None and _is_const(mode) else None,
                "where": self._where or ("scene" if _call_name(node) in {"Scatter3d", "Mesh3d", "Cone", "Surface"} else "xy"),
            }
        )

    def _mpl_axes(self, node):
        nums = []
        for arg in node.args:
            try:
                nums.append(_consts(arg))
            except ValueError:
                nums.append(ast.unparse(arg))
        proj = _kw(node, "projection")
        panel = {
            "args": nums,
            "projection": _consts(proj) if proj is not None and _is_const(proj) else None,
            "xlabel": None,
            "ylabel": None,
            "title": None,
            "traces": [],
        }
        self.mpl.append(panel)
        self._axes["_last"] = panel

    def _mpl_grid(self, node):
        nums = []
        for arg in node.args[:2]:
            try:
                nums.append(_consts(arg))
            except ValueError:
                nums.append(ast.unparse(arg))
        self.mpl.append({"grid": nums, "xlabel": None, "ylabel": None, "title": None, "traces": [], "args": nums})
        self._axes["_last"] = self.mpl[-1]

    def _axis_panel(self, node):
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return self._axes.get(func.value.id) or self._axes.get("_last")
        return self._axes.get("_last")

    def _mpl_style(self, node):
        panel = self._axis_panel(node)
        if panel is None:
            return
        attr = node.func.attr
        if attr in {"set_ylabel", "set_xlabel", "set_title"} and node.args:
            got = _static_name(node.args[0], self._env)
            if isinstance(got, str):
                panel[{"set_ylabel": "ylabel", "set_xlabel": "xlabel", "set_title": "title"}[attr]] = got
            return
        if attr in {"plot", "scatter", "bar"}:
            label = _kw(node, "label")
            panel["traces"].append(
                {
                    "name": _static_name(label, self._env) if label is not None else "",
                    "type": attr,
                    "mode": None,
                    "where": "mpl",
                }
            )

    def _widget(self, node):
        if self._group is None:
            self.push_group("<module>")
        label = None
        if node.args:
            label = _static_name(node.args[0], self._env)
            if label is None:
                try:
                    label = _consts(node.args[0])
                except ValueError:
                    label = ast.unparse(node.args[0])
        item = {"type": _call_name(node).replace("add_", ""), "label": label}
        for key in ("min", "max", "step", "initial_value"):
            src = _kw(node, key)
            if src is None:
                continue
            try:
                item[key] = _consts(src)
            except ValueError:
                if key != "initial_value":
                    item[key] = ast.unparse(src)
        opts = _kw(node, "options")
        if opts is not None:
            try:
                item["options"] = _consts(opts)
            except ValueError:
                pass
        self._group["widgets"].append(item)

    def _scene(self, node):
        if self._group is None:
            self.push_group("<module>")
        path = ""
        if node.args:
            got = _static_name(node.args[0], self._env)
            path = got if isinstance(got, str) else ""
        self._group["scene"].append({"type": _call_name(node).replace("add_", ""), "path": path})

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call):
            name = _call_name(node.value)
            if name in {"update_xaxes", "update_yaxes", "update_layout", "update_scenes"}:
                self._axis_update(node.value)
                return
        self.generic_visit(node)

    def _axis_update(self, node):
        if self._fig is None:
            return
        title = _kw(node, "title_text")
        if title is not None:
            got = _static_name(title, self._env)
            if isinstance(got, str):
                row = _kw(node, "row")
                col = _kw(node, "col")
                try:
                    where = f"r{_consts(row) if row else 1}c{_consts(col) if col else 1}"
                except ValueError:
                    where = "r1c1"
                self._fig["axes"].append({"id": _call_name(node).replace("update_", ""), "title": got, "where": where})
        scene = _kw(node, "scene")
        if isinstance(scene, ast.Dict):
            for key, val in zip(scene.keys, scene.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.endswith("axis_title"):
                    got = _static_name(val, self._env)
                    if isinstance(got, str):
                        self._fig["axes"].append({"id": key.value, "title": got, "where": "scene"})
        for key in node.keywords:
            if key.arg in {"xaxis_title", "yaxis_title", "zaxis_title"}:
                got = _static_name(key.value, self._env)
                if isinstance(got, str):
                    self._fig["axes"].append({"id": key.arg, "title": got, "where": "scene"})


def _is_const(node):
    try:
        _consts(node)
        return True
    except ValueError:
        return False


def _plotly_type(ctor: str) -> str:
    return {
        "Scatter": "scatter",
        "Scatter3d": "scatter3d",
        "Image": "image",
        "Bar": "bar",
        "Cone": "cone",
        "Heatmap": "heatmap",
        "Mesh3d": "mesh3d",
        "Surface": "surface",
    }[ctor]


def python_layout(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    walker = _PyLayout()
    walker.visit(tree)
    figs = [fig for fig in walker.figs if fig["grid"] or fig["traces"] or fig["axes"]]
    groups = walker.groups
    out = {}
    if figs:
        out["figures"] = figs
    if walker.mpl:
        out["mpl"] = walker.mpl
    if groups:
        out["groups"] = groups
    page = _html_assign(tree, "page")
    if page and ("<div" in page or "<figure" in page or "<img" in page):
        out["page"] = html_layout(page)
    return out


def _html_assign(tree: ast.AST, name: str):
    found = []

    class Find(ast.NodeVisitor):
        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
                text = _joined(node.value)
                if text:
                    found.append(text)

    Find().visit(tree)
    return found[-1] if found else ""


def _joined(node) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for part in node.values:
            if isinstance(part, ast.Constant):
                parts.append(str(part.value))
            else:
                parts.append("")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _joined(node.left) + _joined(node.right)
    return ""


def module_constant(path: Path, attr: str) -> str:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == attr:
                    text = _joined(node.value)
                    if text:
                        return text
    raise LookupError(attr)


def function_strings(path: Path, fn: str) -> str:
    tree = ast.parse(path.read_text())
    chunks = []

    class Find(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            if node.name != fn:
                return
            for stmt in node.body:
                self.generic_visit(stmt)

        def visit_Constant(self, node):
            if isinstance(node.value, str):
                chunks.append(node.value)

        def visit_JoinedStr(self, node):
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    chunks.append(part.value)

    Find().visit(tree)
    return "\n".join(chunks)


def html_layout(page: str) -> dict:
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", page, flags=re.I | re.S)
    doc = re.sub(r"<script\b[^>]*>.*?</script>", "", page, flags=re.I | re.S)
    panels = []
    for match in re.finditer(r"<(div|figure|img|table|section|canvas|video|main|header)\b([^>]*)>", doc, re.I):
        attrs = dict(re.findall(r"([:\w-]+)\s*=\s*[\"']([^\"']*)[\"']", match.group(2)))
        tag = match.group(1).lower()
        if "id" in attrs or tag == "video":
            panels.append({"tag": tag, "id": attrs.get("id")})
    buttons = [html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", b)).strip()) for b in re.findall(r"<button\b[^>]*>(.*?)</button>", doc, re.S | re.I)]
    ranges = _html_ranges(doc)
    options = [html.unescape(re.sub(r"\s+", " ", t).strip()) for t in re.findall(r"<option\b[^>]*>(.*?)</option>", doc, re.S | re.I)]
    captions = [html.unescape(re.sub(r"<[^>]+>", "", t).strip()) for t in re.findall(r"<figcaption>(.*?)</figcaption>", doc, re.S | re.I)]
    captions += [html.unescape(t.strip()) for t in re.findall(r"class=[\"']cap[\"'][^>]*>\s*<b>(.*?)</b>", doc, re.S)]
    script = "\n".join(scripts)
    traces = _js_traces(script)
    if not traces:
        traces = _js_traces(page)
    return {
        "panels": panels,
        "buttons": buttons,
        "ranges": ranges,
        "options": options,
        "captions": captions,
        "axes": _js_axes(script or page),
        "rebinds": _js_rebinds(script),
        "traces": traces,
    }


def _html_ranges(doc: str) -> list:
    ranges = []
    for match in re.finditer(r"<input\b([^>]*)>", doc, re.I):
        attrs = dict(re.findall(r"([:\w-]+)\s*=\s*[\"']([^\"']*)[\"']", match.group(1)))
        if attrs.get("type", "").lower() != "range":
            continue
        ranges.append({"id": attrs.get("id")})
    return ranges


def _js_axes(script: str) -> list:
    axes = []
    for match in re.finditer(r"axisLock\(\s*([\"'])([^\"']*)\1", script):
        axes.append({"id": "axisLock", "titles": [match.group(2)], "domain": None})
    for match in re.finditer(r"\b((?:x|y|z)axis\d*)\s*:\s*\{", script):
        try:
            block = _balanced(script, match.end() - 1, ("{", "}"))
        except ValueError:
            continue
        titles = _axis_titles(script, block)
        domain = re.search(r"domain\s*:\s*\[([^\]]*)\]", block)
        axes.append(
            {
                "id": match.group(1),
                "titles": titles,
                "domain": re.sub(r"\s+", "", domain.group(1)) if domain else None,
            }
        )
    return axes


def _axis_titles(script: str, block: str) -> list:
    quoted = re.findall(r"title\s*:\s*(?:\{\s*text\s*:\s*)?[\"']([^\"']*)[\"']", block)
    if quoted:
        return quoted
    ident = re.search(r"title\s*:\s*([A-Za-z_][\w]*)", block)
    if not ident:
        return []
    assign = re.search(rf"(?:const|let|var)\s+{ident.group(1)}\s*=\s*([^;]+);", script)
    if not assign:
        return []
    return re.findall(r"[\"']([^\"']*)[\"']", assign.group(1))


def _js_rebinds(script: str) -> list:
    out = []
    for match in re.finditer(r"(\w+)\.forEach\(\s*(?:tr|\w+)\s*=>\s*\{([^{}]*)\}", script):
        body = match.group(2)
        item = {"var": match.group(1)}
        for axis, value in re.findall(r"(xaxis|yaxis)\s*=\s*[\"']([^\"']+)[\"']", body):
            item[axis] = value
        if len(item) > 1:
            out.append(item)
    return out


def _js_functions(script: str) -> dict:
    found = {}
    patterns = (
        r"(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)\s*\{",
        r"(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\(([^)]*)\)\s*=>\s*[\{\(]",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, script):
            open_at = match.end() - 1
            pair = ("{", "}") if script[open_at] == "{" else ("(", ")")
            try:
                body = _balanced(script, open_at, pair)
            except ValueError:
                continue
            params = [p.strip() for p in match.group(2).split(",") if p.strip()]
            found[match.group(1)] = {"params": params, "body": body, "start": match.start()}
    return found


def _js_calls(body: str):
    calls = []
    for match in re.finditer(r"(?<![\w.])([A-Za-z_$][\w$]*)\s*\(", body):
        name = match.group(1)
        if name in _SKIP_CALLS:
            continue
        prev = body[max(0, match.start() - 12) : match.start()]
        if prev.rstrip().endswith("function"):
            continue
        try:
            blob = _balanced(body, match.end() - 1)
        except ValueError:
            continue
        inner = blob[1:-1]
        calls.append((match.start(), name, _split_args(inner), inner))
    calls.sort()
    return calls


def _split_args(inner: str) -> list:
    args = []
    start = 0
    depth = 0
    i = 0
    while i < len(inner):
        ch = inner[i]
        if ch in "\"'`":
            q = ch
            i += 1
            while i < len(inner):
                if inner[i] == "\\":
                    i += 2
                    continue
                if inner[i] == q:
                    break
                i += 1
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(inner[start:i].strip())
            start = i + 1
        i += 1
    tail = inner[start:].strip()
    if tail:
        args.append(tail)
    return args


def _name_templates(arg: str) -> list:
    arg = arg.strip()
    if not arg:
        return []
    if re.fullmatch(r"[\"'].*[\"']", arg, re.S):
        return [arg[1:-1]]
    if "?" in arg and ":" in arg:
        head, rest = arg.split("?", 1)
        depth = 0
        for i, ch in enumerate(rest):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                return _name_templates(rest[:i]) + _name_templates(rest[i + 1 :])
        del head
    chunks = []
    for match in re.finditer(r"[\"']([^\"']*)[\"']|([A-Za-z_][\w.]*)", arg):
        if match.group(1) is not None:
            chunks.append(match.group(1))
        else:
            tok = match.group(2)
            if tok in {"null", "true", "false", "undefined"}:
                continue
            chunks.append("{" + tok + "}")
    if not any(c.startswith("{") or c for c in chunks):
        return []
    text = "".join(chunks).strip()
    return [text] if text else []


def _leaf(fn, funcs) -> bool:
    if "name" not in fn["params"]:
        return False
    for _, name, _, _ in _js_calls(fn["body"]):
        if name in funcs and name != "line":
            return False
    return True


def _leaf_style(fn) -> tuple:
    typ = re.search(r"type\s*:\s*[\"'](\w+)[\"']", fn["body"])
    mode = re.search(r"mode\s*:\s*[\"']([^\"']+)[\"']", fn["body"])
    if typ:
        return typ.group(1), mode.group(1) if mode else None
    if "line:" in fn["body"] or "line :" in fn["body"]:
        return "scatter", "lines"
    return "scatter", None


def _object_around(body: str, pos: int) -> str:
    idx = pos
    while idx > 0:
        start = body.rfind("{", 0, idx)
        if start < 0:
            break
        try:
            blob = _balanced(body, start, ("{", "}"))
        except ValueError:
            idx = start
            continue
        if start <= pos < start + len(blob):
            return blob
        idx = start
    return body[max(0, pos - 180) : pos + 180]


def _mode_in(obj: str):
    expr = re.search(r"(?<![\w])mode\s*:\s*([^,\n}]+)", obj)
    if not expr:
        return None
    lits = re.findall(r"[\"']([^\"']+)[\"']", expr.group(1))
    if not lits:
        return None
    return "|".join(lits)


def _js_traces(script: str) -> list:
    funcs = _js_functions(script)
    entries = [name for name, fn in funcs.items() if "Plotly.react" in fn["body"] or "Plotly.newPlot" in fn["body"]]
    if not entries and ("Plotly.newPlot" in script or "Plotly.react" in script):
        funcs["__script__"] = {"params": [], "body": script, "start": 0}
        entries = ["__script__"]
    callee_where = {}
    for fn in funcs.values():
        for panel, callee in re.findall(r"Plotly\.(?:react|newPlot)\(\s*[\"']([^\"']+)[\"']\s*,\s*(\w+)\s*\(", fn["body"]):
            callee_where[callee] = panel
    traces = []

    def where_default(name, current):
        fn = funcs[name]
        ids = re.findall(r"Plotly\.(?:react|newPlot)\(\s*[\"']([^\"']+)[\"']", fn["body"])
        if len(ids) == 1:
            return ids[0]
        return callee_where.get(name, current)

    def collect(name, bound, where, stack):
        if name in stack or name not in funcs:
            return
        fn = funcs[name]
        where = where_default(name, where)
        events = []
        for match in re.finditer(r"Plotly\.(?:react|newPlot)\(\s*[\"']([^\"']+)[\"']", fn["body"]):
            events.append((match.start(), "where", match.group(1)))
        for match in re.finditer(r"\bname\s*:\s*[\"']([^\"']+)[\"']", fn["body"]):
            obj = _object_around(fn["body"], match.start())
            typ = re.search(r"type\s*:\s*[\"'](\w+)[\"']", obj)
            mode = _mode_in(obj)
            yaxis = re.search(r"yaxis\s*:\s*[\"'](y\d*)[\"']", obj)
            events.append((match.start(), "obj", (match.group(1), typ.group(1) if typ else "scatter", mode, yaxis.group(1) if yaxis else None)))
        for pos, called, args, _inner in _js_calls(fn["body"]):
            if called in funcs:
                events.append((pos, "call", (called, args)))
        events.sort(key=lambda item: item[0])
        multi = len(re.findall(r"Plotly\.(?:react|newPlot)\(\s*[\"']", fn["body"])) > 1
        cursor = where if not multi else None
        for _pos, kind, payload in events:
            if kind == "where":
                cursor = payload
                continue
            if kind == "obj":
                nm, typ, mode, axis = payload
                traces.append({"name": nm, "type": typ, "mode": mode, "where": cursor or where, "axis": axis, "dash": None})
                continue
            called, args = payload
            child = funcs[called]
            if _leaf(child, funcs):
                _emit_leaf(child, args, bound, cursor or where, traces)
            else:
                child_bound = dict(bound)
                for param, arg in zip(child["params"], args):
                    key = param.split("=")[0].strip()
                    lits = re.findall(r"[\"']([^\"']*)[\"']", arg)
                    if len(lits) == 1 and re.fullmatch(r"[\"'].*[\"']", arg.strip()):
                        child_bound[key] = lits[0]
                    elif key in child_bound:
                        child_bound.pop(key)
                collect(called, child_bound, cursor or where, stack | {name})

    for entry in entries:
        collect(entry, {}, None, set())
    return traces


def _emit_leaf(fn, args, bound, where, traces) -> None:
    params = [p.split("=")[0].strip() for p in fn["params"]]
    try:
        name_arg = args[params.index("name")]
    except (ValueError, IndexError):
        return
    try:
        axis_arg = args[params.index("axis")]
    except (ValueError, IndexError):
        axis_arg = None
    dash_arg = None
    if "dash" in params:
        try:
            dash_arg = args[params.index("dash")]
        except IndexError:
            dash_arg = None
    axis = _resolve_axis(axis_arg, fn, bound)
    dash = None
    if dash_arg and re.fullmatch(r"[\"'].*[\"']", dash_arg.strip()):
        dash = dash_arg.strip()[1:-1]
    typ, mode = _leaf_style(fn)
    for name in _name_templates(name_arg):
        traces.append({"name": name, "type": typ, "mode": mode, "where": where, "axis": axis, "dash": dash})


def _resolve_axis(axis_arg, fn, bound):
    if not axis_arg:
        return None
    token = axis_arg.strip()
    if re.fullmatch(r"[\"']x\d*[\"']", token):
        raw = token[1:-1]
        if 'replace("x", "y")' in fn["body"] or "replace('x', 'y')" in fn["body"]:
            return "y" + raw[1:]
        return raw
    if re.fullmatch(r"[A-Za-z_][\w]*", token) and token in bound:
        raw = bound[token]
        if isinstance(raw, str) and re.fullmatch(r"x\d*", raw) and 'replace("x", "y")' in fn["body"]:
            return "y" + raw[1:]
        return raw
    return None


def layout_of(meta: dict) -> dict:
    path = ROOT / meta["file"]
    kind = meta["kind"]
    if kind == "blocked":
        err = blocked_import(path)
        return {
            "error_type": type(err).__name__,
            "error_contains": meta["error_contains"],
            "blocked": err_matches(err, meta),
        }
    if kind == "alias":
        text = path.read_text()
        return {"source_has": [bit for bit in meta["source_has"] if bit in text]}
    if kind == "html":
        return html_layout(module_constant(path, meta["attr"]))
    if kind == "html_fn":
        return html_layout(function_strings(path, meta["fn"]))
    if kind == "py":
        return python_layout(path)
    raise KeyError(kind)


def blocked_import(path: Path):
    import sys

    folder = str(path.parent)
    sys.path.insert(0, folder)
    try:
        name = path.stem
        sys.modules.pop(name, None)
        try:
            __import__(name)
        except Exception as exc:
            return exc
        raise AssertionError(f"{name} imported")
    finally:
        sys.path.remove(folder)


def err_matches(err: BaseException, meta: dict) -> bool:
    return type(err).__name__ == meta["error_type"] and meta["error_contains"] in str(err)


def page_text(meta: dict) -> str:
    path = ROOT / meta["file"]
    if meta["kind"] == "html":
        return module_constant(path, meta["attr"])
    if meta["kind"] == "html_fn":
        return function_strings(path, meta["fn"])
    if meta["kind"] == "py" and meta.get("html_assign"):
        return _html_assign(ast.parse(path.read_text()), meta["html_assign"])
    return ""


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


def catalog_record(meta: dict, layout: dict) -> dict:
    rec = {
        "file": meta["file"],
        "entry": meta["entry"],
        "port": meta["port"],
        "shows": meta["shows"],
        "kind": meta["kind"],
        "layout": layout,
    }
    return rec


def main() -> None:
    import yaml

    viewers = {}
    for meta in VIEWERS:
        layout = layout_of(meta)
        viewers[meta["id"]] = catalog_record(meta, layout)
        ntrace = _count_traces(layout)
        print(f"{meta['id']}: traces={ntrace} kind={meta['kind']}")
    SPEC.write_text(
        "# Locked viewer layouts. Add traces inside a panel; do not change this file without Vat.\n"
        + yaml.safe_dump({"viewers": viewers}, sort_keys=False, allow_unicode=True, width=120)
    )
    print(SPEC)


def _count_traces(layout) -> int:
    if not isinstance(layout, dict):
        return 0
    total = len(layout.get("traces") or [])
    for fig in layout.get("figures") or []:
        total += len(fig.get("traces") or [])
    for panel in layout.get("mpl") or []:
        total += len(panel.get("traces") or [])
    for group in layout.get("groups") or []:
        total += len(group.get("scene") or [])
    page = layout.get("page")
    if isinstance(page, dict):
        total += len(page.get("traces") or [])
    return total


if __name__ == "__main__":
    main()
