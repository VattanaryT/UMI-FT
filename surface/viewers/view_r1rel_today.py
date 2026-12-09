#!/usr/bin/env python3
"""Viewer for today's r1rel-local rollouts plus the 5845 run.

Reads r1rel_today_viewer.json. Does not edit view_rollout.py and does not
write the control logs. Binds 127.0.0.1 on the port in that config.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import zarr

CONFIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("r1rel_today_viewer.json")


def _angle(a, b) -> float:
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def _mesh(path: str) -> dict:
    field = np.load(path)
    faces = np.asarray(field["faces"])
    step = max(1, len(faces) // 4000)
    faces = faces[::step]
    return {
        "x": field["vertices"][:, 0].tolist(),
        "y": field["vertices"][:, 1].tolist(),
        "z": field["vertices"][:, 2].tolist(),
        "i": faces[:, 0].tolist(),
        "j": faces[:, 1].tolist(),
        "k": faces[:, 2].tolist(),
    }


def _demo_xyz(zarr_path: str, episode: str):
    demo_g = zarr.open(zarr_path, mode="r")["data"][episode]
    demo_pose = np.asarray(demo_g["ts_pose_fb_0"], dtype=np.float64)
    return demo_pose[np.arange(0, len(demo_pose), 20), :3]


def _dense_force(episode_dir: str, t0: float):
    import re

    path = Path(episode_dir) / "robot_data_0.json"
    if not path.is_file():
        return [], []
    text = path.read_text(errors="replace")
    stamps = [float(x) for x in re.findall(r'"robot_time_stamps":\s*([0-9.eE+-]+)', text)]
    wr = [np.fromstring(x, sep=",") for x in re.findall(r'"robot_wrench":\s*\[([^\]]+)\]', text)]
    times, mag = [], []
    for ts, wrench in zip(stamps, wr):
        if wrench.size >= 3:
            times.append(ts / 1000.0 - t0)
            mag.append(float(np.linalg.norm(wrench[:3])))
    return times, mag


def _named_marks(times, mag, targets):
    if not times or not targets:
        return []
    t = np.asarray(times)
    f = np.asarray(mag)
    cursor = float(t[-1] - 4.0)
    marks = []
    for target in targets:
        hit = np.where((t >= cursor) & (np.abs(f - float(target)) <= 1.5))[0]
        if len(hit) == 0:
            window = np.where(t >= cursor)[0]
            if len(window) == 0:
                continue
            hit = window[int(np.argmin(np.abs(f[window] - float(target))))]
            hit = np.array([hit])
        j = int(hit[0])
        cursor = float(t[j])
        marks.append({"t": float(t[j]), "f": float(f[j]), "name": f"{f[j]:.0f} N"})
    return marks


def _load(cfg: dict) -> dict:
    import os

    os.environ["UMIFT_WORKCELL_EXTRINSICS"] = cfg["extrinsics"]
    fields = cfg.get("fields") or {"mold": cfg["field"]}
    os.environ["UMIFT_R1REL_LOCAL_FIELD"] = fields.get("r1rel", next(iter(fields.values())))
    from surface.field.fixb_field import FixBMoldField
    from surface.labels.fixb_labels import pose7_to_Rp
    from surface.backends.hardware.r1rel_local import _field_query, _project_points, tangent_flip
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from PyriteEnvSuites.env_runners.umift_env_runner import pose7_batch_to_fixture

    T = load_workcell_extrinsics().T_fixture_from_right_base
    Tb = np.linalg.inv(T)
    meshes = {key: _mesh(path) for key, path in fields.items()}
    molds = {key: FixBMoldField(path) for key, path in fields.items()}
    demo_vn = []
    demo_tt = []
    if cfg.get("demos"):
        demos = {
            key: _demo_xyz(item["zarr"], item["episode"]).tolist()
            for key, item in cfg["demos"].items()
        }
        demo_spec = cfg["demos"]["r1rel"]
    elif cfg.get("demo_zarr"):
        demos = {"mold": _demo_xyz(cfg["demo_zarr"], cfg["demo_episode"]).tolist()}
        demo_spec = {"zarr": cfg["demo_zarr"], "episode": cfg["demo_episode"]}
    else:
        demos = {}
        demo_spec = None
    if demo_spec is not None:
        demo_g = zarr.open(demo_spec["zarr"], mode="r")["data"][demo_spec["episode"]]
        demo_pose = np.asarray(demo_g["ts_pose_fb_0"], dtype=np.float64)
        demo_t = np.asarray(demo_g["robot_time_stamps_0"], dtype=np.float64).reshape(-1)
        if len(demo_t) > 2 and float(np.median(np.diff(demo_t))) > 0.2:
            demo_t = demo_t / 1000.0
        take = np.arange(0, len(demo_pose), 20)
        for i in range(1, len(take)):
            p0 = demo_pose[take[i - 1], :3]
            p1 = demo_pose[take[i], :3]
            dt = float(demo_t[take[i]] - demo_t[take[i - 1]])
            if dt <= 1e-6:
                continue
            n = _field_query(p0)[:, 2]
            demo_vn.append(float(np.dot(p1 - p0, n) / dt))
            demo_tt.append(float(demo_t[take[i]] - demo_t[0]))

    runs = []
    for spec in cfg["runs"]:
        group = zarr.open(spec["path"], mode="r")
        names = sorted(
            [k for k in group.keys() if str(k).startswith("horizon_")],
            key=lambda s: int(str(s).split("_")[1]),
        )
        rows = []
        depth_all = []
        fired_cycles = 0
        t0 = None
        for name in names:
            action = group[name]["action"]
            tcp = np.asarray(group[name]["obs_inference"]["ts_pose_fb_0"]).reshape(7)
            nominal = np.asarray(action["ts_nominal_targets_0"], dtype=np.float64).reshape(-1, 7)
            virtual = np.asarray(action["ts_virtual_targets_0"], dtype=np.float64).reshape(-1, 7)
            stamps = np.asarray(action["timestamps_s"], dtype=np.float64).reshape(-1)
            k_raw = np.asarray(action["stiffness_raw_0"], dtype=np.float64).reshape(-1)
            if t0 is None:
                t0 = float(stamps[0])
            mesh_key = spec.get("mesh", "mold")
            mold = molds.get(mesh_key) or next(iter(molds.values()))
            tcp_fix = pose7_batch_to_fixture(tcp.reshape(1, 7), T)[0, :3]
            ens_fix = (T[:3, :3] @ nominal[:, :3].T).T + T[:3, 3]
            vt_fix = (T[:3, :3] @ virtual[:, :3].T).T + T[:3, 3]
            q = mold.query(tcp_fix.reshape(1, 3))
            n_tcp = np.asarray(q["R"], dtype=np.float64).reshape(3, 3)[:, 2]
            n_tcp = n_tcp / np.linalg.norm(n_tcp)
            foot = np.asarray(q["x_s"], dtype=np.float64).reshape(3)
            vt_depth = -np.sum((vt_fix - foot) * n_tcp, axis=1)
            n_ens = np.asarray(mold.query(ens_fix[0].reshape(1, 3))["R"]).reshape(3, 3)[:, 2]
            face_angle = _angle(n_tcp, n_ens)
            has_raw = "raw_action21" in action and "vt_depth_raw_m" in action
            if has_raw:
                raw = np.asarray(action["raw_action21"], dtype=np.float64)
                _Rf, pf = pose7_to_Rp(pose7_batch_to_fixture(tcp.reshape(1, 7), T))
                R = Tb[:3, :3] @ tangent_flip(_field_query(pf[0]))
                fresh = tcp[:3] + R @ raw[0, :3]
                fresh_vt = tcp[:3] + R @ raw[0, 9:12]
                fresh_fix = T[:3, :3] @ fresh + T[:3, 3]
                fresh_vt_fix = T[:3, :3] @ fresh_vt + T[:3, 3]
                depth_log = np.asarray(action["vt_depth_raw_m"], dtype=np.float64).reshape(-1)
                depth_all.append(depth_log)
                fired = np.asarray(action["vt_clamp_fired"]).reshape(-1)
                if np.any(fired):
                    fired_cycles += 1
                depth_sent = float(depth_log[0] * 1000)
                fresh_mm = float(np.linalg.norm(fresh - tcp[:3]) * 1000)
            else:
                fresh_fix = ens_fix[0]
                fresh_vt_fix = vt_fix[0]
                depth_all.append(vt_depth)
                depth_sent = float(vt_depth[0] * 1000)
                fresh_mm = float(np.linalg.norm(nominal[0, :3] - tcp[:3]) * 1000)
            wrench = np.asarray(action["wrench"], dtype=np.float64).reshape(-1)[:3]
            Rtcp, _ = pose7_to_Rp(tcp.reshape(1, 7))
            force_fix = T[:3, :3] @ (Rtcp[0] @ wrench)
            fn = float(np.dot(force_fix, n_tcp))
            fabs = float(np.linalg.norm(wrench))
            rows.append(
                {
                    "t": float(stamps[0] - t0),
                    "tcp": tcp_fix.tolist(),
                    "fresh": np.asarray(fresh_fix).reshape(3).tolist(),
                    "ens": ens_fix[0].tolist(),
                    "fresh_vt": np.asarray(fresh_vt_fix).reshape(3).tolist(),
                    "sent_vt": vt_fix[0].tolist(),
                    "fresh_mm": fresh_mm,
                    "ens_mm": float(np.linalg.norm(nominal[0, :3] - tcp[:3]) * 1000),
                    "depth_fresh": float(np.max(vt_depth) * 1000),
                    "depth_sent": depth_sent,
                    "angle": face_angle,
                    "angle_tcp": face_angle,
                    "angle_nom": face_angle,
                    "fn": fn,
                    "fabs": fabs,
                    "k": float(k_raw[0]),
                    "vn": 0.0,
                    "spike": 0,
                }
            )
        if not rows:
            print(f"{spec['label']}: no horizons", flush=True)
            runs.append(
                {
                    "label": spec["label"],
                    "line": f"{spec['label']}: no horizons logged",
                    "mesh": spec.get("mesh", "mold"),
                    "compare": False,
                    "rows": [],
                    "force_t": [],
                    "force_f": [],
                    "marks": [],
                }
            )
            continue
        depth_cat = np.concatenate(depth_all) * 1000.0
        episode = str(group.attrs.get("episode_data_folder", "") or "")
        force_t, force_f = _dense_force(episode, t0)
        marks = _named_marks(force_t, force_f, spec.get("marks") or [])
        if len(force_t) > 2500:
            step = max(1, len(force_t) // 2500)
            force_t, force_f = force_t[::step], force_f[::step]
        if not marks and force_t:
            ft = np.asarray(force_t)
            ff = np.asarray(force_f)
            last = -1e9
            for i in range(1, len(ff) - 1):
                if ff[i] < 60 or ff[i] < ff[i - 1] or ff[i] < ff[i + 1]:
                    continue
                if ft[i] - last < 1.5:
                    continue
                last = float(ft[i])
                marks.append({"t": float(ft[i]), "f": float(ff[i]), "name": f"{ff[i]:.0f} N"})
        for row in rows:
            if any(abs(row["t"] - mark["t"]) < 0.7 for mark in marks):
                row["spike"] = 1
        k_med = float(np.median([row["k"] for row in rows]))
        line = (
            f"{spec['label']}: median VT depth {np.median(depth_cat):.0f} mm, "
            f"press stiffness {k_med:.0f} N/m, vt-clamp fired on {fired_cycles}/{len(names)} cycles"
        )
        print(line, flush=True)
        runs.append(
            {
                "label": spec["label"],
                "line": line,
                "mesh": spec.get("mesh", "mold"),
                "compare": bool(spec.get("compare")),
                "rows": rows,
                "force_t": force_t,
                "force_f": force_f,
                "marks": marks,
            }
        )
    first_mesh = next(iter(meshes))
    if demos:
        demo_xyz = demos.get("r1rel", demos.get("mold", next(iter(demos.values()))))
    else:
        demo_xyz = []
    return {
        "meshes": meshes,
        "mesh": meshes[first_mesh],
        "demos": demos,
        "demo_xyz": demo_xyz,
        "demo_t": demo_tt,
        "demo_vn": demo_vn,
        "runs": runs,
    }


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>r1rel today</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { margin: 0; font: 14px/1.4 sans-serif; background: #16181d; color: #e8eaed; }
  header { padding: 10px 14px; background: #22262e; }
  select, button { background: #111; color: #eee; border: 1px solid #444; padding: 4px 8px; }
  button.on { background: #3d4f63; }
  main { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 8px; }
  figure { margin: 0; background: #1c2028; min-height: 320px; }
  .full { grid-column: 1 / -1; }
  p { color: #9aa0a6; padding: 0 14px 12px; }
</style>
<header>
  <span id="tabs"></span>
  <label>Rollout <select id="run"></select></label>
  <span id="line"></span>
</header>
<main>
  <figure id="path" class="full"></figure>
  <figure id="gap"></figure>
  <figure id="depth"></figure>
  <figure id="force"></figure>
  <figure id="stiff"></figure>
  <figure id="angle" class="full"></figure>
  <figure id="cmp-force" class="full"></figure>
  <figure id="cmp-path" class="full"></figure>
</main>
<p id="note"></p>
<script>
const axis = {color: "#9aa0a6", gridcolor: "#2c313a"};
const layout2 = {paper_bgcolor: "#1c2028", plot_bgcolor: "#1c2028", font: {color: "#ddd"},
  margin: {l: 48, r: 12, t: 36, b: 36}, xaxis: axis, yaxis: axis, legend: {orientation: "h"}};
const layout3 = {paper_bgcolor: "#1c2028", plot_bgcolor: "#1c2028", font: {color: "#ddd"},
  scene: {aspectmode: "data"}, margin: {l: 0, r: 0, t: 36, b: 0}, legend: {orientation: "h"}};
let payload = null;
function col(rows, key, axis) {
  return rows.map(row => row[key][axis]);
}
function line(name, x, y, color) {
  return {type: "scatter", mode: "lines", name, x, y, line: {color, width: 2}};
}
function meshOf(key) {
  const src = (payload.meshes && payload.meshes[key]) || payload.mesh;
  return {type: "mesh3d", name: "mold", x: src.x, y: src.y, z: src.z,
    i: src.i, j: src.j, k: src.k, opacity: 0.35, color: "#8aa4b8", hoverinfo: "skip"};
}
function demoOf(key) {
  const xyz = (payload.demos && payload.demos[key]) || payload.demo_xyz || [];
  return {type: "scatter3d", mode: "lines", name: "demo ep39",
    x: xyz.map(p => p[0]), y: xyz.map(p => p[1]), z: xyz.map(p => p[2]),
    line: {color: "#5dade2", width: 2}};
}
function marks(run) {
  const m = run.marks || [];
  return {type: "scatter", mode: "markers+text", name: "spike",
    x: m.map(p => p.t), y: m.map(p => p.f), text: m.map(p => p.name),
    textposition: "top center", marker: {color: "#f4d03f", size: 9, symbol: "diamond"}};
}
function draw() {
  const run = payload.runs[document.getElementById("run").value];
  const rows = run.rows || [];
  if (!rows.length) {
    document.getElementById("line").textContent = run.line;
    Plotly.newPlot("path", [meshOf(run.mesh)], {...layout3, title: "no TCP samples"});
    for (const id of ["gap", "depth", "force", "stiff", "angle", "cmp-force", "cmp-path"]) {
      Plotly.purge(id);
    }
    return;
  }
  const t = rows.map(r => r.t);
  document.getElementById("line").textContent = run.line;
  const path = (name, key, color) => ({type: "scatter3d", mode: "lines", name,
    x: col(rows, key, 0), y: col(rows, key, 1), z: col(rows, key, 2), line: {color, width: 5}});
  const spikes = rows.filter(r => r.spike);
  Plotly.newPlot("path", [
    meshOf(run.mesh),
    demoOf(run.mesh),
    path("TCP", "tcp", "#e8eaed"),
    path("nominal", "ens", "#e74c3c"),
    path("VT", "sent_vt", "#2ecc71"),
    {type: "scatter3d", mode: "markers", name: "spike cycle",
      x: spikes.map(r => r.tcp[0]), y: spikes.map(r => r.tcp[1]), z: spikes.map(r => r.tcp[2]),
      marker: {color: "#f4d03f", size: 4}},
  ], {...layout3, title: "TCP on the mold"});
  Plotly.newPlot("gap", [
    line("nominal − TCP", t, rows.map(r => r.ens_mm), "#e74c3c"),
  ], {...layout2, title: "nominal distance from TCP (mm)", xaxis: {...axis, title: "s"}});
  Plotly.newPlot("depth", [
    line("max VT depth in the chunk", t, rows.map(r => r.depth_fresh), "#af7ac5"),
    line("first-step VT depth", t, rows.map(r => r.depth_sent), "#2ecc71"),
  ], {...layout2, title: "commanded VT depth, positive inside (mm)", xaxis: {...axis, title: "s"}});
  const forceX = (run.force_t && run.force_t.length) ? run.force_t : t;
  const forceY = (run.force_f && run.force_f.length) ? run.force_f : rows.map(r => r.fabs);
  Plotly.newPlot("force", [
    line("|F|", forceX, forceY, "#e74c3c"),
    marks(run),
  ], {...layout2, title: "force, spike cycles marked", xaxis: {...axis, title: "s"}, yaxis: {...axis, title: "N"}});
  Plotly.newPlot("stiff", [
    line("press stiffness", t, rows.map(r => r.k), "#5dade2"),
  ], {...layout2, title: "commanded press stiffness (N/m)", xaxis: {...axis, title: "s"}});
  Plotly.newPlot("angle", [
    line("field normal, TCP vs nominal", t, rows.map(r => r.angle), "#f4d03f"),
  ], {...layout2, title: "TCP vs nominal face angle (deg)", xaxis: {...axis, title: "s"}});
  const cmp = payload.runs.filter(r => r.compare);
  const colors = ["#e74c3c", "#5dade2", "#2ecc71"];
  Plotly.newPlot("cmp-force", cmp.flatMap((r, i) => [
    line(r.label, r.force_t, r.force_f, colors[i % colors.length]),
    {...marks(r), name: r.label + " spike", marker: {color: colors[i % colors.length], size: 10, symbol: "diamond"}},
  ]), {...layout2, title: "halfway-stringer spikes", xaxis: {...axis, title: "s"}, yaxis: {...axis, title: "N"}});
  const cmpMesh = cmp.length ? meshOf(cmp[0].mesh) : meshOf(run.mesh);
  Plotly.newPlot("cmp-path", [cmpMesh, ...cmp.map((r, i) => pathFrom(r, colors[i % colors.length]))],
    {...layout3, title: "TCP paths of the two spike runs"});
}
function pathFrom(run, color) {
  return {type: "scatter3d", mode: "lines+markers", name: run.label,
    x: col(run.rows, "tcp", 0), y: col(run.rows, "tcp", 1), z: col(run.rows, "tcp", 2),
    line: {color, width: 5},
    marker: {size: run.rows.map(r => r.spike ? 6 : 0), color: "#f4d03f"}};
}
const TRAINING_NOTE =
  "Yellow marks are force spikes. The bottom plots overlay the two halfway-stringer aborts (5732 from d, 6303 from t). " +
  "VT depth is the commanded target into the mold. The face angle is the field normal at the TCP versus at the nominal.";
function fillSelect() {
  const select = document.getElementById("run");
  select.innerHTML = payload.runs.map((run, i) => `<option value="${i}">${run.label}</option>`).join("");
  select.onchange = draw;
}
function showTab(i) {
  payload = window.__tabs[i].data;
  document.querySelectorAll("#tabs button").forEach((btn, j) => btn.classList.toggle("on", j === i));
  document.getElementById("note").textContent = window.__tabs[i].note || TRAINING_NOTE;
  fillSelect();
  draw();
}
fetch("/api/data").then(r => r.json()).then(data => {
  if (data.tabs) {
    window.__tabs = data.tabs;
    const bar = document.getElementById("tabs");
    bar.innerHTML = data.tabs.map((tab, i) => `<button type="button">${tab.title}</button>`).join(" ");
    bar.querySelectorAll("button").forEach((btn, i) => { btn.onclick = () => showTab(i); });
    showTab(0);
    return;
  }
  payload = data;
  fillSelect();
  document.getElementById("note").textContent = TRAINING_NOTE;
  draw();
});
</script>
"""


TRAINING_NOTE = (
    "Yellow marks are force spikes. The bottom plots overlay the two halfway-stringer "
    "aborts (5732 from d, 6303 from t). VT depth is the commanded target into the mold. "
    "The face angle is the field normal at the TCP versus at the nominal."
)


def main() -> None:
    paths = [Path(arg) for arg in sys.argv[1:]] or [CONFIG]
    configs = [json.loads(path.read_text()) for path in paths]
    if len(configs) == 1:
        body = json.dumps(_load(configs[0])).encode()
    else:
        tabs = []
        for index, cfg in enumerate(configs):
            tabs.append(
                {
                    "title": cfg.get("title") or ("training mold" if index == 0 else f"tab {index + 1}"),
                    "note": cfg.get("note") if cfg.get("note") is not None else (TRAINING_NOTE if index == 0 else ""),
                    "data": _load(cfg),
                }
            )
        body = json.dumps({"tabs": tabs}).encode()
    cfg = configs[0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print("[view_r1rel_today]", fmt % args, flush=True)

        def do_GET(self):
            if self.path.startswith("/api/data"):
                blob = body
                ctype = "application/json"
            elif self.path == "/":
                blob = PAGE.encode()
                ctype = "text/html; charset=utf-8"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    port = int(cfg["port"])
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[view_r1rel_today] http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
