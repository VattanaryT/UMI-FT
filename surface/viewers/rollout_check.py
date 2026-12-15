#!/usr/bin/env python3
"""Read-only rollout viewer. Mold, field, measured TCP, and the 8 N contact check.

Does not command the arm. Port 8094. Not 8765, 8766, 8802, 8803, or 8811.

The runner writes each horizon inside the control loop
(umift_env_runner.py log_horizon at the call near line 4274; wrench near
1567; ts_pose_fb near 1596; DirectoryStore opened near 3088). This viewer
reopens the zarr on each poll, so a live episode is visible before it ends.
Refusals are read from safety_aborts.jsonl and from the horizon guard
attribute. Nothing here writes the control log.

On the laptop:

  ssh -L 8094:127.0.0.1:8094 geodude-control

Then open http://127.0.0.1:8094

On this machine, with the system Python (it has viser and zarr):

  cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames
  /usr/bin/python3 surface/viewers/rollout_check.py --preset subtle \\
      --replay /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_subtle_ft/ep_002
  /usr/bin/python3 surface/viewers/rollout_check.py --preset bell --replay <episode> --no-plots
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
import zarr

PORT = 8094
FORCE_ON_N = 8.0
GUI_PERIOD_S = 0.2
PLOT_WINDOW_S = 20.0
ORIGIN_AXES_LENGTH = 0.02
ORIGIN_AXES_RADIUS = 0.001
REPO = Path(__file__).resolve().parents[2]
THIN_CAD = Path("/mnt/data/umidata/ft/held_out_mold/thin_stringer/thin_web_fill_fixture.ply")
# Dropdown names are the session names. The yaml stem is the file that the
# launch configs already point at. Bell is the v4 training mold.
MOLD_YAML = {
    "bell": "training_stringer_v4",
    "subtle": "subtle_stringer",
    "thin": "thin_stringer_cad",
}
# First wrench sample at or above 8 N, one per episode. Signed distance is this
# viewer's closest-point distance at the TCP origin. Angle is tool +z against
# the inward normal, the same axis _clamp_tilt_to_normal holds to −n.
# Bell uses the v5 onset band. v5 has the same field and October extrinsics as
# v4; the v4 band was inflated by field dropouts. Angle p90 is tool +z on the
# 58 v5 onsets. Subtle angle p90 is tool +z on its 6 episodes.
PRESETS = {
    "bell": {"onset": {"sd_p10_mm": -0.2, "sd_p90_mm": 4.1, "ang_p90_deg": 25.1}},
    "subtle": {"onset": {"sd_p10_mm": -0.5, "sd_p90_mm": 13.8, "ang_p90_deg": 35.1}},
    "thin": {"onset": None},
}
_EMPTY_PLOT = (np.zeros(2, dtype=np.float64), np.full(2, np.nan))


def _abs_path(value) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else REPO / path


def preset_from_yaml(name: str) -> dict:
    """Field, mesh, and extrinsics from surface/configs/molds/<stem>.yaml."""
    stem = MOLD_YAML[name]
    path = REPO / "surface" / "configs" / "molds" / f"{stem}.yaml"
    doc = yaml.safe_load(path.read_text()) or {}
    field = _abs_path(doc.get("field"))
    extrinsics = _abs_path(doc.get("extrinsics"))
    cad = None
    if field is None:
        cad = _abs_path(doc.get("scan_ply"))
        if cad is None and name == "thin":
            cad = THIN_CAD
    return {
        "name": name,
        "yaml": path,
        "field": None if field is None else str(field),
        "extrinsics": None if extrinsics is None else str(extrinsics),
        "cad": None if cad is None else str(cad),
        "onset": PRESETS[name]["onset"],
    }


def episodes_with_zarr(run: Path) -> list[Path]:
    """ep_* folders that actually contain a zarr. Empty aborted folders are skipped."""
    eps = [p for p in sorted(run.glob("ep_*")) if p.is_dir() and (p / ".zgroup").is_file()]
    if eps:
        return eps
    if (run / ".zgroup").is_file():
        return [run]
    return []


def _quat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def onset_ok(sd_mm: float, ang_deg: float, band: dict) -> bool:
    return (
        float(band["sd_p10_mm"]) <= sd_mm <= float(band["sd_p90_mm"])
        and ang_deg <= float(band["ang_p90_deg"])
    )


def _quat_from_R(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = float(np.trace(R))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return -q if q[0] < 0.0 else q


def _trimesh():
    import trimesh

    return trimesh


def arrow_samples(verts, faces, frames, along: int = 16, across: int = 3):
    """One arrow per cell of the surface, not per vertex index.

    A 1 mm chord puts almost every vertex on the curved end. The straight
    section is a few large triangles, so striding the vertex array never
    lands there. Binning face centers along the two long axes keeps both.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces)
    frames = np.asarray(frames, dtype=np.float64)
    tri = verts[faces]
    centers = tri.mean(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    normal = frames[faces][:, :, :, 2].mean(axis=1)
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    span = centers.max(axis=0) - centers.min(axis=0)
    axes = np.argsort(span)[::-1]

    def _bin(values, count):
        lo = float(values.min())
        hi = float(values.max())
        if hi <= lo:
            return np.zeros(len(values), dtype=np.int64)
        scaled = (values - lo) / (hi - lo + 1e-12)
        return np.minimum((scaled * count).astype(np.int64), count - 1)

    key = _bin(centers[:, int(axes[0])], along) * across + _bin(centers[:, int(axes[1])], across)
    chosen = {}
    for index in np.argsort(area):
        chosen[int(key[index])] = int(index)
    selected = np.fromiter(chosen.values(), dtype=np.int64)
    return centers[selected], normal[selected]


class Mold:
    """Field mesh in the fixture frame, drawn in the right-arm base when extrinsics exist."""

    def __init__(self, preset: dict):
        self.name = str(preset.get("name") or "")
        self.yaml_path = preset.get("yaml")
        self.extrinsics = None
        self.query = None
        self.band = preset.get("onset")
        self.frame_lines = None
        self.center = np.zeros(3)
        self.span = 0.3
        trimesh = _trimesh()
        if preset["cad"] is not None:
            self.display = trimesh.load(preset["cad"], process=False)
            self.frame_name = "fixture (CAD only, no extrinsics)"
            self._finish()
            return
        data = np.load(preset["field"])
        verts = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"])
        self.faces = faces
        self.normals = np.asarray(data["normals"], dtype=np.float64)
        raw = yaml.safe_load(Path(preset["extrinsics"]).read_text())
        self.extrinsics = np.asarray(raw["T_right_base_from_fixture"], dtype=np.float64)
        placed = (self.extrinsics[:3, :3] @ verts.T).T + self.extrinsics[:3, 3]
        self.display = trimesh.Trimesh(vertices=placed, faces=faces, process=False)
        self.query = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        self.frame_name = "right_base"
        frames = np.asarray(data["frames"], dtype=np.float64)
        origins, n_fix = arrow_samples(verts, faces, frames)
        n_base = (self.extrinsics[:3, :3] @ n_fix.T).T
        origin = (self.extrinsics[:3, :3] @ origins.T).T + self.extrinsics[:3, 3]
        self.frame_lines = np.stack([origin, origin + 0.02 * n_base], axis=1)
        self._finish()

    def _finish(self) -> None:
        verts = np.asarray(self.display.vertices, dtype=np.float64)
        if len(verts) == 0:
            return
        self.center = verts.mean(axis=0)
        self.span = float(np.max(verts.max(axis=0) - verts.min(axis=0)))

    def measure(self, pose7: np.ndarray):
        """Signed distance (m) and the angle between tool +z and the inward normal."""
        if self.query is None or self.extrinsics is None:
            return None
        pose7 = np.asarray(pose7, dtype=np.float64).reshape(7)
        T_fix = np.linalg.inv(self.extrinsics)
        p_fix = T_fix[:3, :3] @ pose7[:3] + T_fix[:3, 3]
        closest, _dist, tri = _trimesh().proximity.closest_point(self.query, p_fix.reshape(1, 3))
        n = self.normals[self.faces[int(tri[0])]].mean(axis=0)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        sd = float(np.dot(p_fix - closest[0], n))
        into = T_fix[:3, :3] @ _quat_wxyz(pose7[3:])[:, 2]
        into = into / max(float(np.linalg.norm(into)), 1e-12)
        cos = float(np.clip(np.dot(into, -n), -1.0, 1.0))
        closest_base = self.extrinsics[:3, :3] @ closest[0] + self.extrinsics[:3, 3]
        return sd, float(np.degrees(np.arccos(cos))), closest_base


def camera_pose(mold: Mold) -> tuple[np.ndarray, np.ndarray]:
    """Look at the mesh center from the operator side, above the part.

    +Y is down and +Z is toward the operator, so the offset is -Y and +Z.
    """
    center = np.asarray(mold.center, dtype=np.float64)
    dist = max(0.55, float(mold.span) * 1.6)
    direction = np.array([0.2, -0.45, 0.85], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    return center, center + direction * dist


def aim_camera(server, mold: Mold) -> None:
    """Orbit target is the mold center. Connected clients move; new ones inherit it."""
    center, position = camera_pose(mold)
    server.initial_camera.up = (0.0, -1.0, 0.0)
    server.initial_camera.look_at = tuple(float(v) for v in center)
    server.initial_camera.position = tuple(float(v) for v in position)
    for client in server.get_clients().values():
        try:
            client.camera.up_direction = (0.0, -1.0, 0.0)
            client.camera.position = tuple(float(v) for v in position)
            client.camera.look_at = tuple(float(v) for v in center)
        except Exception:
            continue
    print(
        f"[camera] look_at {center[0]:+.3f} {center[1]:+.3f} {center[2]:+.3f}",
        flush=True,
    )


def _pose_cmd(group) -> np.ndarray | None:
    for bucket in ("obs_inference", "action"):
        node = group[bucket] if bucket in group else None
        if node is not None and "ts_pose_cmd_live_0" in node:
            return np.asarray(node["ts_pose_cmd_live_0"], dtype=np.float64).reshape(-1)[:7]
    return None


def first_crossing(rows: list[dict]) -> dict | None:
    """First sample where wrist force reaches 8 N."""
    prev = 0.0
    for row in rows:
        if prev < FORCE_ON_N <= row["force"]:
            return row
        prev = row["force"]
    return None


def _horizon_time(node, index: int) -> float:
    """Seconds from a logged stamp. RGB id is the dry-run clock at 15 Hz."""
    action = node["action"] if "action" in node else None
    if action is not None and "timestamps_s" in action:
        stamps = np.asarray(action["timestamps_s"], dtype=np.float64).reshape(-1)
        if stamps.size and np.isfinite(stamps[-1]):
            return float(stamps[-1])
    for bucket in ("meta", "obs_inference"):
        if bucket in node and node[bucket].attrs.get("hardware_time_s") is not None:
            return float(node[bucket].attrs["hardware_time_s"])
    rgb = node.attrs.get("source_rgb_id")
    if rgb is not None:
        return float(rgb) / 15.0
    return float(index) * 0.8


def read_horizon(group, index: int) -> dict | None:
    try:
        node = group[f"horizon_{index}"]
        pose = np.asarray(node["obs_inference"]["ts_pose_fb_0"], dtype=np.float64).reshape(-1)
        wrench = np.asarray(node["action"]["wrench"], dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if pose.size < 7 or wrench.size < 3:
        return None
    action = node["action"]
    return {
        "i": index,
        "pose": pose[:7],
        "force": float(np.linalg.norm(wrench[:3])),
        "wrench": np.asarray(wrench[:3], dtype=np.float64),
        "nominal": _track(action, "ts_nominal_targets_0") or _track_pose(_pose_cmd(node)),
        "virtual": _track(action, "ts_virtual_targets_0"),
        "guard": str(node.attrs.get("guard") or ""),
        "t": _horizon_time(node, index),
    }


def _track_pose(pose7):
    if pose7 is None:
        return None
    pose7 = np.asarray(pose7, dtype=np.float64).reshape(-1)
    if pose7.size < 7:
        return None
    return {"xyz": pose7[:3].reshape(1, 3), "wxyz": pose7[3:7]}


def _track(node, key: str):
    """SE3 (H, 4, 4) or pose7 (H, 7). The runner logs pose7; the dry-run logs SE3."""
    if key not in node:
        return None
    raw = np.asarray(node[key], dtype=np.float64)
    if raw.shape[-2:] == (4, 4):
        mats = raw.reshape(-1, 4, 4)
        return {"xyz": mats[:, :3, 3], "wxyz": _quat_from_R(mats[0, :3, :3])}
    if raw.ndim == 1 and raw.size >= 7:
        raw = raw.reshape(1, -1)
    if raw.ndim == 2 and raw.shape[0] == 7 and raw.shape[1] != 7:
        raw = raw.T
    if raw.ndim == 2 and raw.shape[1] >= 7:
        return {"xyz": raw[:, :3], "wxyz": raw[0, 3:7]}
    return None


def horizon_ids(path: Path) -> list[int]:
    group = zarr.open(str(path), mode="r")
    ids = []
    for key in group.keys():
        if key.startswith("horizon_"):
            try:
                ids.append(int(key.split("_", 1)[1]))
            except ValueError:
                continue
    return sorted(ids)


def write_onset(run: Path, episode: str, row: dict) -> Path:
    dest = run / f"{episode}_contact_onset.json"
    dest.write_text(json.dumps(row, indent=2) + "\n")
    return dest


def _rows(path: Path) -> list[dict]:
    group = zarr.open(str(path), mode="r")
    return [row for i in horizon_ids(path) if (row := read_horizon(group, i))]


def is_dry_episode(path: Path | None) -> bool:
    """A dry-run replay has no physical contact onset."""
    if path is None:
        return False
    if "dry" in path.parts:
        return True
    if not (path / ".zgroup").is_file():
        return False
    try:
        group = zarr.open(str(path), mode="r")
    except Exception:
        return False
    return bool(group.attrs.get("dry_run"))


def _log_onset(mold: Mold, run: Path, episode: str, rows: list[dict], dry: bool = False) -> str:
    if dry:
        print("[onset] n/a (dry-run)", flush=True)
        return "\n\nonset n/a"
    hit = first_crossing(rows)
    if hit is None or mold.query is None:
        return ""
    measured = mold.measure(hit["pose"])
    if measured is None:
        return ""
    if mold.band is None:
        return ""
    sd_mm, ang = measured[0] * 1e3, measured[1]
    ok = onset_ok(sd_mm, ang, mold.band)
    path = write_onset(
        run,
        episode,
        {
            "episode": episode,
            "horizon": int(hit["i"]),
            "force_n": hit["force"],
            "signed_distance_mm": sd_mm,
            "normal_angle_deg": ang,
            "ok": ok,
        },
    )
    mark = "GREEN" if ok else "RED"
    band = mold.band
    print(f"[onset] {mark} sd {sd_mm:+.2f} mm  angle {ang:.2f} deg -> {path}")
    return (
        f"\n\nonset {mark} h {hit['i']} sd {sd_mm:+.2f} mm "
        f"(band {band['sd_p10_mm']:+.1f}..{band['sd_p90_mm']:+.1f}) "
        f"angle {ang:.2f} deg (p90 {band['ang_p90_deg']:.1f})"
    )


def rolling(rows: list[dict], current: dict, window_s: float = PLOT_WINDOW_S) -> list[dict]:
    """Samples in the last ``window_s`` ending at ``current``."""
    t1 = float(current["t"])
    picked = [row for row in rows if row["i"] <= current["i"] and float(row["t"]) >= t1 - window_s]
    return picked or [current]


def plot_arrays(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """Time relative to the newest sample, and one series. At least two points."""
    if not rows:
        return _EMPTY_PLOT
    t = np.asarray([float(row["t"]) for row in rows], dtype=np.float64)
    y = np.asarray([float(row.get(key, np.nan)) for row in rows], dtype=np.float64)
    t = t - t[-1]
    for i in range(1, t.size):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-3
    if t.size == 1:
        t = np.array([t[0] - 1e-3, t[0]], dtype=np.float64)
        y = np.array([y[0], y[0]], dtype=np.float64)
    return t, y


def refusal_notes(episode: Path) -> list[dict]:
    path = episode / "safety_aborts.jsonl"
    if not path.is_file():
        return []
    notes = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            notes.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return notes


def refusal_count(episode: Path, rows: list[dict]) -> int:
    """Clamp refusals already logged. The jsonl wins when the runner wrote one."""
    notes = [
        note
        for note in refusal_notes(episode)
        if str(note.get("trigger", "")).startswith("clamp_")
    ]
    if notes or (episode / "safety_aborts.jsonl").is_file():
        return len(notes)
    return sum(1 for row in rows if str(row.get("guard", "")).startswith(("HELD", "REFUSED")))


def guard_status(row: dict, episode: Path) -> str:
    if row.get("guard"):
        return str(row["guard"])
    for note in refusal_notes(episode):
        if int(note.get("horizon", -1)) != int(row["i"]):
            continue
        angle = note.get("angle_deg")
        shown = "n/a" if angle is None else f"{float(angle):.1f}"
        if note.get("trigger") == "clamp_normal_abort":
            return f"ABORT {shown} deg"
        if note.get("trigger") == "clamp_refusal":
            return f"HELD {shown} deg"
    return "sent"


def launch_record(source: Path | None) -> dict:
    """What the launcher already wrote next to the episode. Empty when it is absent."""
    info = {
        "yaml": "",
        "checkpoint": "",
        "checkpoint_sha": "",
        "normalizer_sha": "",
        "mold": "",
        "episode": "" if source is None else str(source),
    }
    if source is None:
        return info
    run = source if (source / "launch_resolved.yaml").is_file() else source.parent
    path = run / "launch_resolved.yaml"
    if (source / ".zgroup").is_file():
        info["episode"] = str(source)
    if not path.is_file():
        return info
    doc = yaml.safe_load(path.read_text()) or {}
    info.update(
        {
            "yaml": str(path),
            "checkpoint": str(doc.get("checkpoint") or ""),
            "checkpoint_sha": str(doc.get("checkpoint_sha256") or ""),
            "normalizer_sha": str(doc.get("normalizer_sha256") or ""),
            "mold": str(doc.get("mold") or ""),
        }
    )
    return info


def format_launch(info: dict, markdown: bool = False) -> str:
    rows = (
        ("yaml", info["yaml"] or "n/a"),
        ("checkpoint", info["checkpoint"] or "n/a"),
        ("ckpt sha", info["checkpoint_sha"] or "n/a"),
        ("normalizer sha", info["normalizer_sha"] or "n/a"),
        ("mold", info["mold"] or "n/a"),
        ("episode", info["episode"] or "n/a"),
    )
    if markdown:
        return "\n".join(f"- {key}: `{value}`" for key, value in rows)
    return "\n".join(f"[launch] {key} {value}" for key, value in rows)


def _remember_measure(mold: Mold, row: dict) -> None:
    if row.get("measured_mold") == mold.name and "sd_mm" in row:
        return
    measured = mold.measure(row["pose"])
    row["measured_mold"] = mold.name
    if measured is None:
        row["sd_mm"] = float("nan")
        row["ang_deg"] = float("nan")
        row["closest"] = None
        return
    row["sd_mm"] = float(measured[0] * 1e3)
    row["ang_deg"] = float(measured[1])
    row["closest"] = measured[2]


def _readings(row: dict, n_ref: int, guard: str, onset_txt: str) -> str:
    sd = row.get("sd_mm", float("nan"))
    ang = row.get("ang_deg", float("nan"))
    if sd is None or not np.isfinite(sd):
        sd_line = "signed distance n/a"
        ang_line = "contact angle n/a"
    else:
        sd_line = f"signed distance {sd:+.2f} mm"
        ang_line = f"contact angle {ang:.2f} deg"
    return (
        f"horizon {row['i']}\n\n"
        f"force {row['force']:.2f} N\n\n"
        f"{sd_line}\n\n"
        f"{ang_line}\n\n"
        f"refusals {n_ref}\n\n"
        f"guard {guard}"
        f"{onset_txt}"
    )


def _path(track):
    if track is None or len(track["xyz"]) < 2:
        return None
    xyz = np.asarray(track["xyz"], dtype=np.float64)
    return np.stack([xyz[:-1], xyz[1:]], axis=1)


def _set_line(handle, points) -> None:
    handle.visible = points is not None
    if points is not None:
        handle.points = points


def _set_frame(handle, track) -> None:
    if track is None:
        handle.visible = False
        return
    handle.position = tuple(float(v) for v in np.asarray(track["xyz"])[0])
    handle.wxyz = tuple(float(v) for v in track["wxyz"])
    handle.visible = True


def _add_field(server, mold: Mold):
    if mold.frame_lines is None:
        return None
    return server.scene.add_line_segments(
        "/field", points=mold.frame_lines, colors=(30, 90, 180), thickness=0.0015
    )


def _add_plot(gui, title: str, label: str, color: str, visible: bool):
    return gui.add_uplot(
        data=_EMPTY_PLOT,
        series=({"label": "s"}, {"label": label, "stroke": color}),
        scales={"x": {"time": False}},
        axes=({"scale": "x", "label": "s"}, {"scale": "y"}),
        title=title,
        height=120,
        aspect=3.2,
        legend={"show": False},
        visible=visible,
    )


def _serve(preset_name: str, source: Path | None, live: bool, plots: bool) -> None:
    import viser

    mold = Mold(preset_from_yaml(preset_name))
    server = viser.ViserServer(host="127.0.0.1", port=PORT)
    # The origin triad sits on the arm base, about a meter from the mold.
    # Keep it short so the mesh is the thing in frame.
    server.scene.add_frame(
        "/right_base", axes_length=ORIGIN_AXES_LENGTH, axes_radius=ORIGIN_AXES_RADIUS
    )
    mesh = server.scene.add_mesh_trimesh("/mold", mold.display)
    field = _add_field(server, mold)
    aim_camera(server, mold)
    active = preset_name
    mold_dd = server.gui.add_dropdown("mold", tuple(MOLD_YAML), initial_value=preset_name)
    info = launch_record(source)
    print(format_launch(info), flush=True)
    print(f"viser http://127.0.0.1:{PORT}  frame={mold.frame_name}", flush=True)
    print(f"[mold] {preset_name} {mold.yaml_path}", flush=True)
    slider = None
    cached: list[dict] = []
    dry = is_dry_episode(source)
    onset_txt = ""
    logged = ""
    if source is not None and not live and (source / ".zgroup").is_file():
        cached = _rows(source)
        if cached:
            start = 0
            for index, sample in enumerate(cached):
                if str(sample.get("guard", "")).startswith(("HELD", "REFUSED", "ABORT")):
                    start = index
                    break
            slider = server.gui.add_slider("horizon", 0, len(cached) - 1, 1, start)
            onset_txt = _log_onset(mold, source.parent, source.name, cached, dry=dry)
    with server.gui.add_folder("Readings"):
        readout = server.gui.add_markdown("mold and field only" if source is None else "waiting")
        plots_cb = server.gui.add_checkbox("plots", plots)
        force_plot = _add_plot(server.gui, "force", "N", "#b42828", plots)
        sd_plot = _add_plot(server.gui, "signed distance", "mm", "#1e78dc", plots)
    with server.gui.add_folder("Launch", expand_by_default=False):
        launch_md = server.gui.add_markdown(format_launch(info, markdown=True))
    if source is None:
        shown = "/mold /field" if field is not None else "/mold"
        print(f"scene {shown}  no tcp", flush=True)
        while True:
            if mold_dd.value != active:
                mesh, field, mold, active = _apply_mold(server, mold_dd, mesh, field, mold, active)
            time.sleep(GUI_PERIOD_S)
    tcp = server.scene.add_frame("/tcp", axes_length=0.05, axes_radius=0.002)
    nominal = server.scene.add_frame("/nominal", axes_length=0.04, axes_radius=0.002, visible=False)
    virtual = server.scene.add_frame("/virtual", axes_length=0.035, axes_radius=0.002, visible=False)
    blank = np.zeros((1, 2, 3))
    chunk = server.scene.add_line_segments("/chunk", points=blank, colors=(220, 120, 40), thickness=0.002)
    vt_path = server.scene.add_line_segments("/vt_path", points=blank, colors=(40, 160, 80), thickness=0.002)
    force = server.scene.add_line_segments("/force", points=blank, colors=(180, 40, 40), thickness=0.002)
    sd_line = server.scene.add_line_segments("/sd", points=blank, colors=(30, 120, 220), thickness=0.002)
    shown_episode = ""
    while True:
        if mold_dd.value != active:
            mesh, field, mold, active = _apply_mold(server, mold_dd, mesh, field, mold, active)
            if cached:
                onset_txt = _log_onset(mold, source.parent, source.name, cached, dry=dry)
        row = None
        rows: list[dict] = []
        episode = source
        if live:
            try:
                eps = episodes_with_zarr(source)
                if eps:
                    episode = eps[-1]
                    rows = _rows(episode)
                    row = rows[-1] if rows else None
                    key = episode.name
                    if key != shown_episode:
                        shown_episode = key
                        info = launch_record(episode)
                        info["episode"] = str(episode)
                        launch_md.content = format_launch(info, markdown=True)
                        print(format_launch(info), flush=True)
                    if rows and logged != key:
                        text = _log_onset(mold, source, key, rows, dry=is_dry_episode(episode))
                        logged = key if text else logged
                        onset_txt = text
            except Exception:
                row = None
        elif cached and slider is not None:
            rows = cached
            row = cached[int(slider.value)]
            episode = source
        if row is None:
            time.sleep(GUI_PERIOD_S)
            continue
        pose = row["pose"]
        tcp.position = tuple(float(v) for v in pose[:3])
        tcp.wxyz = tuple(float(v) for v in pose[3:])
        _set_frame(nominal, row["nominal"])
        _set_frame(virtual, row["virtual"])
        _set_line(chunk, _path(row["nominal"]))
        _set_line(vt_path, _path(row["virtual"]))
        f_base = _quat_wxyz(pose[3:]) @ np.asarray(row["wrench"], dtype=np.float64)
        mag = float(np.linalg.norm(f_base))
        if mag < 1e-6:
            _set_line(force, None)
        else:
            tip = pose[:3] + f_base / mag * (0.04 * min(mag, 80.0) / 80.0)
            _set_line(force, np.stack([pose[:3], tip]).reshape(1, 2, 3))
        _remember_measure(mold, row)
        if row.get("closest") is None:
            _set_line(sd_line, None)
        else:
            _set_line(sd_line, np.stack([pose[:3], row["closest"]]).reshape(1, 2, 3))
        n_ref = refusal_count(episode, rows)
        guard = guard_status(row, episode)
        readout.content = _readings(row, n_ref, guard, onset_txt)
        show_plots = bool(plots_cb.value)
        force_plot.visible = show_plots
        sd_plot.visible = show_plots
        if show_plots:
            window = rolling(rows, row)
            for sample in window:
                _remember_measure(mold, sample)
            ft, fy = plot_arrays(window, "force")
            st, sy = plot_arrays(window, "sd_mm")
            force_plot.data = (ft, fy)
            sd_plot.data = (st, sy)
        time.sleep(GUI_PERIOD_S)


def _apply_mold(server, dropdown, mesh, field, mold: Mold, active: str):
    try:
        return _swap_mold(server, mesh, field, mold, dropdown.value, active)
    except Exception as exc:
        print(f"[mold] {exc}", flush=True)
        dropdown.value = active
        return mesh, field, mold, active


def _swap_mold(server, mesh, field, mold: Mold, name: str, active: str):
    nxt = Mold(preset_from_yaml(name))
    mesh.remove()
    if field is not None:
        field.remove()
    mesh = server.scene.add_mesh_trimesh("/mold", nxt.display)
    field = _add_field(server, nxt)
    aim_camera(server, nxt)
    print(f"[mold] {name} {nxt.yaml_path}", flush=True)
    return mesh, field, nxt, name


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only rollout viewer")
    parser.add_argument("--preset", required=True, choices=tuple(PRESETS))
    parser.add_argument("--live", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--no-plots", action="store_true", help="start with the rolling plots hidden")
    args = parser.parse_args()
    if args.live is not None and args.replay is not None:
        raise SystemExit("pass only one of --live or --replay")
    if args.replay is not None and not (args.replay / ".zgroup").is_file():
        eps = episodes_with_zarr(args.replay)
        if not eps:
            raise SystemExit(f"no episode zarr under {args.replay}")
        args.replay = eps[-1]
    source = args.live if args.live is not None else args.replay
    _serve(args.preset, source, live=args.live is not None, plots=not args.no_plots)


if __name__ == "__main__":
    main()
