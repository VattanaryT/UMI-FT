#!/usr/bin/env python3
"""Blue held-out episodes for the rollout viewer and for view_oct --blue.

Read-only on the new held-out outputs. dispatch() is the rollout hook.
BlueView is the dataset-viewer hook and is unused unless --blue is set.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124")
TAG = ROOT / "tag_traj"
MESH_PLY = ROOT / "mold_registration" / "mold_in_traj.ply"
REPORT = ROOT / "mold_registration" / "registration.json"
TRI_CAP = 4000

_MESH: dict | None = None


def _report() -> dict:
    if REPORT.is_file():
        return json.loads(REPORT.read_text())
    return {}


def episode_names() -> list[str]:
    per = _report().get("per_episode", {})
    names = []
    for path in sorted(TAG.glob("*_ee_master.npz")):
        stamp = path.name.replace("_ee_master.npz", "")
        # combine order is filename order, same as acp episode_N
        index = len(names)
        key = f"episode_{index}"
        rms = per.get(key, {}).get("rms_mm")
        label = f"blue_{key}_{stamp}"
        if rms is not None:
            label += f"_{rms:.1f}mm"
        names.append(label)
    return names


def _parse(name: str) -> tuple[str, Path] | None:
    """blue_episode_0_2026-11-24-23.30.05_11.7mm -> (episode_0, npz)."""
    parts = name.split("_")
    if len(parts) < 4 or parts[0] != "blue" or parts[1] != "episode":
        return None
    ep = f"episode_{parts[2]}"
    stamp = parts[3]
    path = TAG / f"{stamp}_ee_master.npz"
    if not path.is_file():
        return None
    return ep, path


def _series(name: str) -> dict | None:
    parsed = _parse(name)
    if parsed is None:
        return None
    ep, path = parsed
    blob = np.load(path)
    pos = np.asarray(blob["pos"], dtype=np.float64)
    time_s = np.asarray(blob["timestamp_sec_unified"], dtype=np.float64).reshape(-1)
    step = max(1, len(pos) // 400)
    index = np.arange(0, len(pos), step)
    foot = np.round(pos[index], 4)
    t = time_s[index] - time_s[0]
    n = len(foot)
    zeros = [0.0] * n
    per = _report().get("per_episode", {})
    rms = per.get(ep, {}).get("rms_mm")
    note = (
        f"{ep} {path.name}  contact residual {rms:.1f} mm against the global "
        f"{_report().get('best', '')} placement ({_report().get('best_rms_mm', float('nan')):.1f} mm). "
        "Mesh is the blue bare scan in the fixture frame."
        if rms is not None
        else path.name
    )
    return {
        "name": name,
        "h": list(range(n)),
        "t": np.round(t, 3).tolist(),
        "foot": foot.tolist(),
        "demo": foot.tolist(),
        "roll": foot[n // 2].tolist(),
        "cmd_twist": zeros,
        "meas_twist": zeros,
        "dn_sched": zeros,
        "sd": zeros,
        "fn": zeros,
        "dn_target": [None] * n,
        "vt": foot.tolist(),
        "cmd": foot.tolist(),
        "cmd_path": [[] for _ in range(n)],
        "meas_path": [[] for _ in range(n)],
        "exec_h": 1,
        "overlay": False,
        "heldout_note": note,
        "video_t0": 0.0,
        "wrist": False,
        "center": False,
        "logged_wrist": False,
    }


def _mesh() -> dict:
    global _MESH
    if _MESH is not None:
        return _MESH
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(MESH_PLY))
    if len(mesh.triangles) > TRI_CAP:
        mesh = mesh.simplify_quadric_decimation(TRI_CAP)
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    _MESH = {
        "x": np.round(v[:, 0], 4).tolist(),
        "y": np.round(v[:, 1], 4).tolist(),
        "z": np.round(v[:, 2], 4).tolist(),
        "i": f[:, 0].astype(int).tolist(),
        "j": f[:, 1].astype(int).tolist(),
        "k": f[:, 2].astype(int).tolist(),
    }
    return _MESH


def dispatch(path: str, query: dict):
    """Return a payload for view_rollout, or None to keep the normal handler."""
    name = (query.get("run") or [""])[0]
    if path == "/api/rollouts":
        return episode_names()
    if not name.startswith("blue_episode_"):
        return None
    if path == "/api/mesh":
        return _mesh()
    if path == "/api/series":
        return _series(name)
    if path == "/api/demo":
        return {"ready": True, "error": "", "h": [], "twist": [], "dn": [], "overlay": False,
                "live_h": [], "live_twist": [], "live_dn": [], "pred": [], "live_foot": [],
                "live_dn_target": [], "live_vt": []}
    if path == "/img":
        return {"_img": "none"}
    return None


ACP = Path("/mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr")
ZARR = Path("/mnt/data/umidata/ft/datasets/blue_stringer_evals/zarr")
DATA_TAG = Path("/mnt/data/umidata/ft/datasets/blue_stringer_evals/tag_traj")
T_NPY = ROOT / "mold_registration" / "T_traj_from_scan.npy"
PER_T = ROOT / "mold_registration" / "per_episode_T.json"
PAD_S = 5.0


class BlueView:
    """view_oct payloads. Mesh moves by each episode's ICP; TCP stays put."""

    def __init__(self) -> None:
        self._verts = None
        self._faces = None
        self._stamps = None
        self._per_t = None
        self._tg = None
        self._color: dict = {}

    def count(self) -> int:
        return len(self.stamps())

    def stamps(self) -> list[str]:
        if self._stamps is None:
            self._stamps = [
                p.name.replace("_ee_master.npz", "") for p in sorted(TAG.glob("*_ee_master.npz"))
            ]
        return self._stamps

    def residual(self, episode: int) -> float:
        return float(_report()["per_episode"][f"episode_{episode}"]["rms_mm"])

    def _base(self):
        if self._verts is None:
            import open3d as o3d

            mesh = o3d.io.read_triangle_mesh(str(MESH_PLY))
            if len(mesh.triangles) > TRI_CAP:
                mesh = mesh.simplify_quadric_decimation(TRI_CAP)
            self._verts = np.asarray(mesh.vertices, dtype=np.float64)
            self._faces = np.asarray(mesh.triangles, dtype=np.int64)
        return self._verts, self._faces

    def placed(self, episode: int):
        verts, faces = self._base()
        if self._tg is None:
            self._tg = np.load(T_NPY)
            self._per_t = json.loads(PER_T.read_text())
        delta = np.asarray(self._per_t[f"episode_{episode}"]["T"], dtype=np.float64) @ np.linalg.inv(
            self._tg
        )
        moved = (delta[:3, :3] @ verts.T).T + delta[:3, 3]
        return moved, faces, float(np.linalg.norm(delta[:3, 3]) * 1000.0)

    def _color_group(self, episode: int):
        stamp = self.stamps()[episode]
        if stamp not in self._color:
            import zarr

            self._color[stamp] = zarr.open(str(ZARR / f"{stamp}_unified.zarr"), "r")["camera/color"]
        return self._color[stamp]

    def frame_times(self, episode: int) -> np.ndarray:
        rel = np.asarray(self._color_group(episode)["timestamp_sec_relative"]).reshape(-1)
        return rel - float(rel[0]) + PAD_S

    def episode(self, episode: int) -> dict:
        import zarr
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation

        ep = zarr.open(str(ACP), "r")["data"][f"episode_{episode}"]
        pose = np.asarray(ep["ts_pose_fb_0"])
        robot_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
        wrench = np.asarray(ep["wrench_left_0"])
        wrench_t = np.asarray(ep["wrench_time_stamps_0"]).reshape(-1)
        t0 = float(np.asarray(ep["rgb_time_stamps_0"]).reshape(-1)[0])
        step = max(1, int(np.ceil(len(pose) / 700)))
        idx = np.arange(0, len(pose), step)
        path = pose[idx, :3]
        tool_z = Rotation.from_quat(pose[idx][:, [4, 5, 6, 3]]).as_matrix()[:, :, 2]
        moved, faces, shift_mm = self.placed(episode)
        _, nn = cKDTree(moved).query(path, k=1)
        fstep = max(1, int(np.ceil(len(wrench) / 1200)))
        fidx = np.arange(0, len(wrench), fstep)
        force = np.linalg.norm(wrench[fidx, :3], axis=1)
        payload = {
            "episode": episode,
            "r4": True,
            "r4vt": False,
            "excluded": False,
            "gap": False,
            "labels": False,
            "frame_t": np.round(self.frame_times(episode), 3).tolist(),
            "path_t": np.round(robot_t[idx] - t0, 3).tolist(),
            "path": np.round(path, 4).tolist(),
            "tool_z": np.round(tool_z, 4).tolist(),
            "foot": np.round(moved[nn], 4).tolist(),
            "force_t": np.round(wrench_t[fidx] - t0, 3).tolist(),
            "force": np.round(force, 2).tolist(),
            "residual_mm": self.residual(episode),
            "placement_mm": round(shift_mm, 1),
            "mesh": {
                "x": np.round(moved[:, 0], 4).tolist(),
                "y": np.round(moved[:, 1], 4).tolist(),
                "z": np.round(moved[:, 2], 4).tolist(),
                "i": faces[:, 0].astype(int).tolist(),
                "j": faces[:, 1].astype(int).tolist(),
                "k": faces[:, 2].astype(int).tolist(),
            },
        }
        import surface.viewers.view_oct as view_oct

        surface.viewers.view_oct.attach_virtual_target(payload, pose[:, :3], surface.viewers.view_oct.virtual_target_xyz(ep), idx)
        old = (view_oct.UNIFIED_DIR, view_oct.TAG_DIR)
        view_oct.UNIFIED_DIR, view_oct.TAG_DIR = ZARR, DATA_TAG
        try:
            view_oct.attach_raw_odom(payload, self.stamps()[episode])
        finally:
            view_oct.UNIFIED_DIR, view_oct.TAG_DIR = old
        return payload

    def handle(self, handler, path: str, args: dict) -> None:
        try:
            episode = int(args.get("ep", "0"))
        except ValueError:
            handler._send(400, b'{"error":"bad episode"}', "application/json")
            return
        if episode < 0 or episode >= self.count():
            handler._send(404, b'{"error":"missing episode"}', "application/json")
            return
        if path == "/api/frame":
            try:
                index = int(args.get("i", "0"))
            except ValueError:
                index = 0
            color = self._color_group(episode)
            n = int(color["frames"].shape[0])
            index = int(np.clip(index, 0, n - 1))
            rgb = np.asarray(color["frames"][index])
            from io import BytesIO

            from PIL import Image

            buf = BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=70)
            handler._send(200, buf.getvalue(), "image/jpeg")
            return
        handler._send(200, json.dumps(self.episode(episode)).encode(), "application/json")

    def patch_page(self, page: str) -> str:
        # Copied page only. view_oct.PAGE stays as it is.
        page = page.replace(
            '<button id="r4" class="on">r4</button>',
            '<button id="r4">r4</button>',
        )
        page = page.replace(
            '<button id="r4vt">r4vt</button>',
            '<button id="r4vt">r4vt</button>\n  <button id="blue" class="on">blue</button>',
        )
        page = page.replace('let mode = "r4";', 'let mode = "blue";')
        page = page.replace(
            "let counts = {r1rel: 50, r4: 50, r4vt: 50};",
            "let counts = {r1rel: 50, r4: 50, r4vt: 50, blue: 6};",
        )
        page = page.replace(
            'r4vtBtn.classList.toggle("on", mode === "r4vt");',
            'r4vtBtn.classList.toggle("on", mode === "r4vt");\n'
            '  const blueBtn = document.getElementById("blue");\n'
            '  if (blueBtn) blueBtn.classList.toggle("on", mode === "blue");',
        )
        page = page.replace(
            'r4vtBtn.onclick = () => setMode("r4vt");',
            'r4vtBtn.onclick = () => setMode("r4vt");\n'
            'const blueBtn0 = document.getElementById("blue");\n'
            'if (blueBtn0) blueBtn0.onclick = () => setMode("blue");',
        )
        page = page.replace("data = d;\n", "data = d;\n  if (d.mesh) mesh = d.mesh;\n")
        page = page.replace(
            'flag.textContent = d.excluded ? "EXCLUDED from r4vt" : (d.r4vt ? "r4vt excludes 35 and 44" : "");',
            'flag.textContent = d.residual_mm != null ? ("residual " + d.residual_mm.toFixed(2) + " mm")'
            ' : (d.excluded ? "EXCLUDED from r4vt" : (d.r4vt ? "r4vt excludes 35 and 44" : ""));',
        )
        page = page.replace(
            'if (d.gap) parts.push("RGB/depth gap > 0.5 s");',
            'if (d.residual_mm != null) parts.push("registration " + d.residual_mm.toFixed(2)'
            ' + " mm, placement " + (d.placement_mm || 0).toFixed(1) + " mm");\n'
            '  if (d.gap) parts.push("RGB/depth gap > 0.5 s");',
        )
        page = page.replace(
            "ep.max = counts.r4 - 1;\n  show(false);",
            "ep.max = (counts.blue || counts.r4) - 1;\n"
            "  const q = new URLSearchParams(location.search);\n"
            "  if (q.has(\"ep\")) ep.value = q.get(\"ep\");\n"
            "  if (q.has(\"fi\")) window.blueSeek = +q.get(\"fi\");\n"
            "  show(false);",
        )
        page = page.replace(
            "function sceneTraces(d) {",
            "function blueLegend(traces) {\n"
            "  if (mode !== \"blue\") return traces;\n"
            "  const spec = {\n"
            "    tcp: [\"measured TCP\", \"#3498db\"],\n"
            "    foot: [\"foot on placed mold\", \"#f4d03f\"],\n"
            "    \"virtual target\": [\"virtual target\", \"#f5b7ff\"],\n"
            "    t265: [\"t265\", \"#ff9f1a\"]\n"
            "  };\n"
            "  traces.forEach(tr => {\n"
            "    if (tr.name === \"measured TCP\") tr.showlegend = false;\n"
            "    if ((tr.name === \"virtual target\" || tr.name === \"t265\") && tr.visible === false) tr.visible = \"legendonly\";\n"
            "    const s = spec[tr.name];\n"
            "    if (!s) return;\n"
            "    tr.name = s[0];\n"
            "    tr.showlegend = true;\n"
            "    if (tr.line) tr.line.color = s[1];\n"
            "  });\n"
            "  return traces;\n"
            "}\n"
            "function sceneTraces(d) {",
        )
        page = page.replace(
            'await Plotly.react("view3d", sceneTraces(d), sceneLayout(), {responsive: true});',
            'await Plotly.react("view3d", blueLegend(sceneTraces(d)), sceneLayout(), {responsive: true});',
        )
        page = page.replace(
            '  const force = line(d.force_t, d.force, "||F||", "#e67e22", "x2");\n'
            "  if (!d.r4) {",
            '  const force = line(d.force_t, d.force, "||F||", "#e67e22", "x2");\n'
            "  if (d.labels === false) return [force];\n"
            "  if (!d.r4) {",
        )
        page = page.replace(
            '  const top = d.r4 ? "v1, v2 (m/s)" : "step in current TCP (m)";\n'
            '  const bot = d.r4 ? "n (m)" : "step rotation (deg)";',
            '  const top = d.labels === false ? "no labels" : (d.r4 ? "v1, v2 (m/s)" : "step in current TCP (m)");\n'
            '  const bot = d.labels === false ? "no labels" : (d.r4 ? "n (m)" : "step rotation (deg)");',
        )
        page = page.replace(
            "  if (!keepFrame) fi = 0;\n",
            "  if (!keepFrame) fi = 0;\n"
            "  if (window.blueSeek != null) { fi = window.blueSeek; window.blueSeek = null; }\n",
        )
        page = page.replace(
            '  wrist.src = "/api/frame?ep=" + data.episode + "&i=" + fi;',
            "  if (mode === \"blue\") preloadBlue(data.episode, data.frame_t.length);\n"
            "  const hit = mode === \"blue\" ? blueFrames.imgs[fi] : null;\n"
            "  wrist.src = (hit && hit.complete && hit.naturalWidth) ? hit.src"
            ' : ("/api/frame?ep=" + data.episode + "&i=" + fi + "&mode=" + mode);',
        )
        page = page.replace(
            "function paintCursor() {",
            "const blueFrames = {ep: -1, imgs: []};\n"
            "function preloadBlue(ep, n) {\n"
            "  if (blueFrames.ep === ep && blueFrames.imgs.length === n) return;\n"
            "  blueFrames.ep = ep;\n"
            "  blueFrames.imgs = new Array(n);\n"
            "  let i = 0;\n"
            "  (function pump() {\n"
            "    if (blueFrames.ep !== ep) return;\n"
            "    for (let k = 0; k < 6 && i < n; k++, i++) {\n"
            "      const img = new Image();\n"
            "      img.src = \"/api/frame?ep=\" + ep + \"&i=\" + i + \"&mode=blue\";\n"
            "      blueFrames.imgs[i] = img;\n"
            "    }\n"
            "    if (i < n) setTimeout(pump, 0);\n"
            "  })();\n"
            "}\n"
            "function paintCursor() {",
        )
        page = page.replace(
            'if (d.residual_mm != null) parts.push("registration " + d.residual_mm.toFixed(2)'
            ' + " mm, placement " + (d.placement_mm || 0).toFixed(1) + " mm");\n',
            'if (d.labels === false) parts.push("no labels");\n'
            '  if (d.residual_mm != null) parts.push("registration " + d.residual_mm.toFixed(2)'
            ' + " mm, placement " + (d.placement_mm || 0).toFixed(1) + " mm");\n',
        )
        return page


def _view_check() -> None:
    view = BlueView()
    assert view.count() == 6
    a = view.episode(0)
    b = view.episode(5)
    assert a["residual_mm"] > 5 and len(a["path"]) > 10
    assert len(a["foot"]) == len(a["path"]) and a["labels"] is False and "v1" not in a
    assert a["vt"] and a["odom"]
    assert abs(a["mesh"]["x"][0] - b["mesh"]["x"][0]) > 1e-4
    rgb = np.asarray(view._color_group(3)["frames"][677])
    assert float(rgb.mean()) > 40
    source = Path(__file__).with_name("view_oct.py").read_text()
    page = view.patch_page(source)
    assert 'id="blue"' in page and 'id="blue"' not in source
    assert "measured TCP" in page and "no labels" in page and "preloadBlue" in page
    print("view-check ok", [round(view.residual(i), 1) for i in range(6)], "shift0", a["placement_mm"])


if __name__ == "__main__":
    _view_check()
