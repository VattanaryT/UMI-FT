#!/usr/bin/env python3
"""Read-only rollout viewer. Mold, field, measured TCP, and the 8 N contact check.

Does not command the arm. Port 8094. Not 8765, 8766, 8802, 8803, or 8811.

The runner writes each horizon inside the control loop
(umift_env_runner.py log_horizon at the call near line 4274; wrench near
1567; ts_pose_fb near 1596; DirectoryStore opened near 3088). This viewer
reopens the zarr on each poll, so a live episode is visible before it ends.

On the laptop:

  ssh -L 8094:127.0.0.1:8094 geodude-control

Then open http://127.0.0.1:8094

On this machine, with the system Python (it has viser and zarr):

  cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-hw_rollout_infra
  /usr/bin/python3 surface/viewers/rollout_check.py --preset bell
  /usr/bin/python3 surface/viewers/rollout_check.py --preset bell \\
      --replay /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_noaug_bell
  /usr/bin/python3 surface/viewers/rollout_check.py --preset subtle \\
      --replay /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_subtle_ft
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml
import zarr

PORT = 8094
FORCE_ON_N = 8.0
REPO = Path(__file__).resolve().parents[2]
THIN_CAD = Path("/mnt/data/umidata/ft/held_out_mold/thin_stringer/thin_web_fill_fixture.ply")
# First wrench sample at or above 8 N, one per episode. Signed distance is this
# viewer's closest-point distance at the TCP origin. Angle is tool +z against
# the inward normal, the same axis _clamp_tilt_to_normal holds to −n.
# Bell uses the v5 onset band. v5 has the same field and October extrinsics as
# v4; the v4 band was inflated by field dropouts. Angle p90 is tool +z on the
# 58 v5 onsets. Subtle angle p90 is tool +z on its 6 episodes.
PRESETS = {
    "bell": {
        "field": "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz",
        "extrinsics": REPO / "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml",
        "cad": None,
        "onset": {"sd_p10_mm": -0.2, "sd_p90_mm": 4.1, "ang_p90_deg": 25.1},
    },
    "subtle": {
        "field": "/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz",
        "extrinsics": REPO / "surface/configs/extrinsics/layup_workcell_extrinsics_20261202_blue_eye.yaml",
        "cad": None,
        "onset": {"sd_p10_mm": -0.5, "sd_p90_mm": 13.8, "ang_p90_deg": 35.1},
    },
    "thin": {"field": None, "extrinsics": None, "cad": THIN_CAD, "onset": None},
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


class Mold:
    """Field mesh in the fixture frame, drawn in the right-arm base when extrinsics exist."""

    def __init__(self, preset: dict):
        self.extrinsics = None
        self.query = None
        self.band = preset.get("onset")
        self.frame_lines = None
        if preset["cad"] is not None:
            self.display = trimesh.load(preset["cad"], process=False)
            self.frame_name = "fixture (CAD only, no extrinsics)"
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
        step = max(1, len(verts) // 80)
        sel = np.arange(0, len(verts), step)
        n_fix = frames[sel, :, 2]
        n_fix = n_fix / np.maximum(np.linalg.norm(n_fix, axis=1, keepdims=True), 1e-12)
        n_base = (self.extrinsics[:3, :3] @ n_fix.T).T
        origin = placed[sel]
        self.frame_lines = np.stack([origin, origin + 0.02 * n_base], axis=1)

    def measure(self, pose7: np.ndarray):
        """Signed distance (m) and the angle between tool +z and the inward normal."""
        if self.query is None or self.extrinsics is None:
            return None
        pose7 = np.asarray(pose7, dtype=np.float64).reshape(7)
        T_fix = np.linalg.inv(self.extrinsics)
        p_fix = T_fix[:3, :3] @ pose7[:3] + T_fix[:3, 3]
        closest, _dist, tri = trimesh.proximity.closest_point(self.query, p_fix.reshape(1, 3))
        n = self.normals[self.faces[int(tri[0])]].mean(axis=0)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        sd = float(np.dot(p_fix - closest[0], n))
        into = T_fix[:3, :3] @ _quat_wxyz(pose7[3:])[:, 2]
        into = into / max(float(np.linalg.norm(into)), 1e-12)
        cos = float(np.clip(np.dot(into, -n), -1.0, 1.0))
        closest_base = self.extrinsics[:3, :3] @ closest[0] + self.extrinsics[:3, 3]
        return sd, float(np.degrees(np.arccos(cos))), closest_base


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


def _log_onset(mold: Mold, run: Path, episode: str, rows: list[dict]) -> str:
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
        f"  onset {mark} h {hit['i']} sd {sd_mm:+.2f} mm "
        f"(band {band['sd_p10_mm']:+.1f}..{band['sd_p90_mm']:+.1f}) "
        f"angle {ang:.2f} deg (p90 {band['ang_p90_deg']:.1f})"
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


def _serve(mold: Mold, source: Path | None, live: bool) -> None:
    import viser

    server = viser.ViserServer(host="127.0.0.1", port=PORT)
    server.scene.add_frame("/right_base", axes_length=0.08, axes_radius=0.003)
    server.scene.add_mesh_trimesh("/mold", mold.display)
    if mold.frame_lines is not None:
        server.scene.add_line_segments(
            "/field", points=mold.frame_lines, colors=(30, 90, 180), thickness=0.0015
        )
    readout = server.gui.add_markdown("mold and field only" if source is None else "waiting")
    print(f"viser http://127.0.0.1:{PORT}  frame={mold.frame_name}", flush=True)
    if source is None:
        shown = "/mold /field" if mold.frame_lines is not None else "/mold"
        print(f"scene {shown}  no tcp", flush=True)
        while True:
            time.sleep(1)
    tcp = server.scene.add_frame("/tcp", axes_length=0.05, axes_radius=0.002)
    nominal = server.scene.add_frame("/nominal", axes_length=0.04, axes_radius=0.002, visible=False)
    virtual = server.scene.add_frame("/virtual", axes_length=0.035, axes_radius=0.002, visible=False)
    blank = np.zeros((1, 2, 3))
    chunk = server.scene.add_line_segments("/chunk", points=blank, colors=(220, 120, 40), thickness=0.002)
    vt_path = server.scene.add_line_segments("/vt_path", points=blank, colors=(40, 160, 80), thickness=0.002)
    force = server.scene.add_line_segments("/force", points=blank, colors=(180, 40, 40), thickness=0.002)
    sd_line = server.scene.add_line_segments("/sd", points=blank, colors=(30, 120, 220), thickness=0.002)
    slider = None
    cached: list[dict] = []
    onset_txt = ""
    logged = ""
    if not live and (source / ".zgroup").is_file():
        cached = _rows(source)
        if cached:
            slider = server.gui.add_slider("horizon", 0, len(cached) - 1, 1, 0)
            onset_txt = _log_onset(mold, source.parent, source.name, cached)
    while True:
        row = None
        if live:
            try:
                eps = episodes_with_zarr(source)
                if eps:
                    rows = _rows(eps[-1])
                    row = rows[-1] if rows else None
                    key = eps[-1].name
                    if rows and logged != key:
                        text = _log_onset(mold, source, key, rows)
                        logged = key if text else logged
                        onset_txt = text
            except Exception:
                row = None
        elif cached and slider is not None:
            row = cached[int(slider.value)]
        if row is None:
            time.sleep(0.2)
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
        measured = mold.measure(pose)
        if measured is None:
            _set_line(sd_line, None)
            sd_txt = "no field"
        else:
            _set_line(sd_line, np.stack([pose[:3], measured[2]]).reshape(1, 2, 3))
            sd_txt = f"sd {measured[0] * 1e3:+.2f} mm  angle {measured[1]:.2f} deg"
        readout.content = f"h {row['i']}  force {row['force']:.2f} N  {sd_txt}{onset_txt}"
        time.sleep(0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only rollout viewer")
    parser.add_argument("--preset", required=True, choices=tuple(PRESETS))
    parser.add_argument("--live", type=Path)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.live is not None and args.replay is not None:
        raise SystemExit("pass only one of --live or --replay")
    if args.replay is not None and not (args.replay / ".zgroup").is_file():
        eps = episodes_with_zarr(args.replay)
        if not eps:
            raise SystemExit(f"no episode zarr under {args.replay}")
        args.replay = eps[-1]
    source = args.live if args.live is not None else args.replay
    _serve(Mold(PRESETS[args.preset]), source, live=args.live is not None)


if __name__ == "__main__":
    main()
