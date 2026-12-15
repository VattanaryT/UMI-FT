"""Append one results row when an episode zarr is finished.

Hardware rows go to results.csv. Dry-run rows go to results_dry.csv.
An ep_* folder with no .zgroup is skipped. Coverage stays blank until a
post-rollout scan is stored; this module does not invent one.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

COLUMNS = (
    "date",
    "run",
    "ep",
    "ckpt_sha",
    "mold",
    "start_episode",
    "base_pose",
    "coverage",
    "normal_force_error_n",
    "contact_pct",
    "onset_sd_mm",
    "onset_ang_deg",
    "onset_pass",
    "max_force_n",
    "abort_trigger",
    "clamp_refusal_pct",
    "zarr_path",
    "video_path",
)

ROLLOUTS = Path("/mnt/data/umidata/ft/vtevy/rollouts")
RESULTS_CSV = ROLLOUTS / "results.csv"
RESULTS_DRY_CSV = ROLLOUTS / "results_dry.csv"
FORCE_ON_N = 8.0
_DATE = __import__("re").compile(r"^\d{4}-\d{2}-\d{2}$")


def has_zarr(episode: Path) -> bool:
    return (Path(episode) / ".zgroup").is_file()


def table_path(episode: Path) -> Path:
    text = str(Path(episode))
    if "/dry/" in text or _is_dry(episode):
        return RESULTS_DRY_CSV
    return RESULTS_CSV


def record_finished_episode(episode, cfg: dict | None = None, dest: Path | None = None) -> Path | None:
    """Append one row. Returns the csv path, or None when there is nothing to append."""
    episode = Path(episode)
    if not has_zarr(episode):
        return None
    if cfg is None:
        cfg = _launch_cfg(episode.parent)
    if cfg is not None and not bool(cfg.get("results", {}).get("auto_append", True)):
        return None
    row = score_episode(episode, cfg or {})
    dest = Path(dest) if dest is not None else table_path(episode)
    if _already(dest, row["zarr_path"]):
        return dest
    _append(dest, row)
    print(f"[results] {dest} {row['run']} {row['ep']}")
    return dest


def score_episode(episode: Path, cfg: dict) -> dict:
    import zarr

    group = zarr.open(str(episode), mode="r")
    ids = _horizon_ids(group)
    rows = [row for i in ids if (row := _read_horizon(group, i))]
    forces = np.array([row["force"] for row in rows], dtype=np.float64) if rows else np.zeros(0)
    contact = forces >= FORCE_ON_N
    guards = [_guard(group, i) for i in ids]
    known = [g for g in guards if g]
    refused = [g for g in known if g.startswith("REFUSED") or g.startswith("HELD")]
    hit = _first_crossing(rows)
    onset = ("n/a", "n/a", "n/a") if _is_dry(episode) else _onset(cfg, hit)
    fn_roll = _normal_force(cfg, rows, contact)
    fn_demo = _demo_normal_force(cfg)
    error = ""
    if fn_roll is not None and fn_demo is not None:
        error = f"{fn_roll - fn_demo:.2f}"
    return {
        "date": _date(episode),
        "run": str(cfg.get("run") or episode.parent.name),
        "ep": episode.name,
        "ckpt_sha": str(cfg.get("checkpoint_sha256") or "")[:12],
        "mold": str(cfg.get("mold") or ""),
        "start_episode": str(cfg.get("start_episode") or ""),
        "base_pose": str(cfg.get("base_pose") or ""),
        "coverage": "",
        "normal_force_error_n": error,
        "contact_pct": f"{100.0 * float(contact.mean()):.1f}" if forces.size else "",
        "onset_sd_mm": onset[0],
        "onset_ang_deg": onset[1],
        "onset_pass": onset[2],
        "max_force_n": f"{float(forces.max()):.1f}" if forces.size else "",
        "abort_trigger": _abort(episode),
        "clamp_refusal_pct": f"{100.0 * len(refused) / len(known):.2f}" if known else "",
        "zarr_path": str(episode),
        "video_path": _video(episode),
    }


def _launch_cfg(run_dir: Path) -> dict | None:
    path = Path(run_dir) / "launch_resolved.yaml"
    if not path.is_file():
        return None
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else None


def _is_dry(episode: Path) -> bool:
    import zarr

    try:
        return bool(zarr.open(str(episode), mode="r").attrs.get("dry_run"))
    except Exception:
        return False


def _date(episode: Path) -> str:
    for part in Path(episode).parts:
        if _DATE.match(part):
            return part
    return datetime.fromtimestamp(Path(episode).stat().st_mtime).strftime("%Y-%m-%d")


# Same bands as surface/viewers/rollout_check.py PRESETS. Tool +z vs inward normal.
_ONSET = {
    "bell": {"sd_p10_mm": -0.2, "sd_p90_mm": 4.1, "ang_p90_deg": 25.1},
    "subtle": {"sd_p10_mm": -0.5, "sd_p90_mm": 13.8, "ang_p90_deg": 35.1},
}


def _horizon_ids(group) -> list[int]:
    ids = []
    for key in group.keys():
        if str(key).startswith("horizon_"):
            try:
                ids.append(int(str(key).split("_", 1)[1]))
            except ValueError:
                continue
    return sorted(ids)


def _read_horizon(group, index: int) -> dict | None:
    try:
        node = group[f"horizon_{index}"]
        pose = np.asarray(node["obs_inference"]["ts_pose_fb_0"], dtype=np.float64).reshape(-1)
        wrench = np.asarray(node["action"]["wrench"], dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if pose.size < 7 or wrench.size < 3:
        return None
    return {"i": index, "pose": pose[:7], "force": float(np.linalg.norm(wrench[:3])), "wrench": wrench[:3]}


def _first_crossing(rows: list[dict]) -> dict | None:
    prev = 0.0
    for row in rows:
        if prev < FORCE_ON_N <= row["force"]:
            return row
        prev = row["force"]
    return None


def _guard(group, index: int) -> str:
    node = group.get(f"horizon_{index}")
    if node is None:
        return ""
    return str(node.attrs.get("guard") or "")


def _abort(episode: Path) -> str:
    path = Path(episode) / "safety_aborts.jsonl"
    if not path.is_file():
        return ""
    names = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            name = str(json.loads(line).get("trigger") or "")
        except json.JSONDecodeError:
            continue
        if name == "clamp_refusal":
            continue
        if name and name not in names:
            names.append(name)
    return ";".join(names)


def _video(episode: Path) -> str:
    cameras = Path(episode) / "cameras"
    found = [cameras / name for name in ("wrist_d405.mp4", "orbbec_center.mp4") if (cameras / name).is_file()]
    return ";".join(str(path) for path in found)


def _onset(cfg, hit) -> tuple[str, str, str]:
    if hit is None or not cfg.get("field") or not cfg.get("extrinsics"):
        return "", "", ""
    mold_name = str(cfg.get("mold") or "")
    if mold_name == "thin_stringer":
        return "", "", ""
    band_name = "subtle" if "subtle" in mold_name or mold_name == "blue" else "bell"
    band = _ONSET[band_name]
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from surface.backends.hardware.r1rel_local import clamp_inward_normal
    from surface.field.fixb_field import FixBMoldField

    T = np.asarray(load_workcell_extrinsics(cfg["extrinsics"]).T_fixture_from_right_base, dtype=np.float64)
    p_fix, R_fix = _fixture_pose(np.asarray(hit["pose"], dtype=np.float64).reshape(1, 7), T)
    field = FixBMoldField(cfg["field"])
    sd_mm = float(np.asarray(field.query(p_fix[0])["sd"]).reshape(-1)[0]) * 1e3
    inward = clamp_inward_normal(field, p_fix[0])
    tool_z = R_fix[0, :, 2]
    tool_z = tool_z / max(float(np.linalg.norm(tool_z)), 1e-12)
    ang = float(np.degrees(np.arccos(float(np.clip(np.dot(tool_z, inward), -1.0, 1.0)))))
    ok = band["sd_p10_mm"] <= sd_mm <= band["sd_p90_mm"] and ang <= band["ang_p90_deg"]
    return f"{sd_mm:.2f}", f"{ang:.2f}", "pass" if ok else "fail"


def _normal_force(cfg, rows, contact) -> float | None:
    if not np.any(contact) or not cfg.get("field") or not cfg.get("extrinsics"):
        return None
    chosen = [row for row, flag in zip(rows, contact) if flag]
    return _median_fn(cfg, [row["pose"] for row in chosen], [row["wrench"] for row in chosen])


def _demo_normal_force(cfg) -> float | None:
    dataset = cfg.get("start_dataset")
    episode = cfg.get("start_episode")
    if not dataset or not episode or not cfg.get("field") or not cfg.get("extrinsics"):
        return None
    import zarr

    group = zarr.open(str(dataset), mode="r")["data"][str(episode)]
    pose = np.asarray(group["ts_pose_fb_0"], dtype=np.float64)[::16]
    wrench = np.asarray(group["wrench_left_0"], dtype=np.float64)
    times_w = np.squeeze(np.asarray(group["wrench_time_stamps_0"], dtype=np.float64))
    times_p = np.squeeze(np.asarray(group["robot_time_stamps_0"], dtype=np.float64))[::16]
    idx = np.clip(np.searchsorted(times_w, times_p), 0, len(wrench) - 1)
    force = np.linalg.norm(wrench[idx, :3], axis=1)
    keep = force >= FORCE_ON_N
    if not np.any(keep):
        return None
    # Training poses are in the fixture frame. The rollout log is in the base frame.
    return _median_fn(cfg, pose[keep], wrench[idx[keep], :3], fixture_pose=True)


def _median_fn(cfg, poses, wrenches, fixture_pose: bool = False) -> float | None:
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from surface.backends.hardware.r1rel_local import clamp_inward_normal
    from surface.field.fixb_field import FixBMoldField

    T_fix = (
        np.eye(4)
        if fixture_pose
        else np.asarray(load_workcell_extrinsics(cfg["extrinsics"]).T_fixture_from_right_base, dtype=np.float64)
    )
    pose = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
    wrench = np.asarray(wrenches, dtype=np.float64).reshape(-1, 3)
    p_fix, R_fix = _fixture_pose(pose, T_fix)
    outward = -clamp_inward_normal(FixBMoldField(cfg["field"]), p_fix)
    force_fix = np.einsum("nij,nj->ni", R_fix, wrench)
    fn = np.einsum("ni,ni->n", outward, force_fix)
    return float(np.median(fn))


def _fixture_pose(pose7, T_fix_from_src):
    from scipy.spatial.transform import Rotation

    quat = pose7[:, 3:7]
    xyzw = np.concatenate([quat[:, 1:], quat[:, :1]], axis=1)
    R = Rotation.from_quat(xyzw).as_matrix()
    p = (T_fix_from_src[:3, :3] @ pose7[:, :3].T).T + T_fix_from_src[:3, 3]
    Rf = np.einsum("ij,njk->nik", T_fix_from_src[:3, :3], R)
    return p, Rf


def _already(path: Path, zarr_path: str) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("zarr_path") == zarr_path:
                return True
    return False


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in COLUMNS})
