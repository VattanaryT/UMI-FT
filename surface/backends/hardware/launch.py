"""Resolve one launch yaml, publish the existing UMIFT_* flags, then start the runner.

    python launch.py configs/launch/r1rel_local_dec01.yaml --resolve
    python launch.py configs/launch/r1rel_local_dec01.yaml --check-log <control_log>
    python launch.py configs/launch/r1rel_local_dec01.yaml --robot

--robot is the only path that imports the runner. A null mold field or extrinsics raises.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError, MissingMandatoryValue

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "surface"
LAUNCH_DIR = SCRIPTS / "configs" / "launch"
MOLD_DIR = SCRIPTS / "configs" / "molds"
# ensemble_decay_m has no runner flag. scan_ply is applied when this yaml is staged.
RUNNER_ENSEMBLE_DECAY_M = 0.01

_SCHEMA = {
    "mode": "???",
    "checkpoint": "???",
    "mold": "???",
    "clamp": {
        "enabled": "???",
        "lateral_mm": "???",
        "depth_mm": "???",
        "mode": "???",
        "hover_mm": "???",
        "accum_mm": "???",
        "demo_path": "???",
    },
    "hist_stiffness": "???",
    "tangential_stiffness": "???",
    "stiffness_floor": "???",
    "stiffness_max": "???",
    "follow_seed_tcp": "???",
    "follow_jump_guard": "???",
    "follow_max_step_deg": "???",
    "follow_omega_deg_s": "???",
    "packer_incremental": "???",
    "ffs_depth": "???",
    "exec_horizon": "???",
    "ensemble": "???",
    "ensemble_decay_m": "???",
    "slow_down_factor": "???",
    "log_dir": None,
    # Path to a pose7 yaml. Omitted on older launches. pose7 may be null until taught.
    "start_pose": None,
}
_MODES = ("r1rel_local", "v4")
_R1REL_ONLY = ("follow_seed_tcp", "follow_jump_guard", "packer_incremental")


def _schema():
    cfg = OmegaConf.create(_SCHEMA)
    OmegaConf.set_struct(cfg, True)
    return cfg


def _as_dict(path: Path) -> dict:
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} is not a mapping")
    return data


def _merge_file(path: Path) -> dict:
    data = _as_dict(path)
    extends = data.pop("extends", None)
    if extends:
        parent = (path.parent / str(extends)).resolve()
        base = _merge_file(parent)
        merged = OmegaConf.merge(base, data)
        return OmegaConf.to_container(merged, resolve=False)
    return data


def load_molds() -> dict:
    molds = {}
    for path in sorted(MOLD_DIR.glob("*.yaml")):
        raw = _as_dict(path)
        for key in ("name", "field", "extrinsics", "scan_ply"):
            if key not in raw:
                raise RuntimeError(f"{path.name} missing {key}")
        name = str(raw["name"])
        molds[name] = raw
        for alias in raw.get("aliases") or []:
            molds[str(alias)] = raw
    return molds


def _abs(path):
    if path is None or path == "":
        return None
    p = Path(str(path))
    if not p.is_absolute():
        p = REPO / p
    return str(p)


def _locate(path: str | Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path.resolve()
    for cand in (SCRIPTS / path, LAUNCH_DIR / path.name):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(path)


def resolve(path: str | Path) -> dict:
    path = _locate(path)
    try:
        cfg = OmegaConf.merge(_schema(), _merge_file(path))
        data = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    except (ConfigKeyError, MissingMandatoryValue) as err:
        raise RuntimeError(str(err)) from err
    if data["mode"] not in _MODES:
        raise RuntimeError(f"mode {data['mode']!r} is not one of {_MODES}")
    if data["mode"] == "v4" and any(data[key] for key in _R1REL_ONLY):
        raise RuntimeError("v4 launch cannot enable r1rel follow or packer flags")
    if data["clamp"]["mode"] not in ("step", "accum"):
        raise RuntimeError(f"clamp.mode {data['clamp']['mode']!r} is not step or accum")
    if abs(float(data["ensemble_decay_m"]) - RUNNER_ENSEMBLE_DECAY_M) > 1e-9:
        raise RuntimeError(
            f"ensemble_decay_m is {data['ensemble_decay_m']}; the runner hardcodes "
            f"{RUNNER_ENSEMBLE_DECAY_M} and has no flag for it"
        )
    mold = load_molds().get(str(data["mold"]))
    if mold is None:
        raise RuntimeError(f"unknown mold {data['mold']!r}")
    if not mold.get("field"):
        raise RuntimeError(f"mold {mold['name']} field is null")
    if not mold.get("extrinsics"):
        raise RuntimeError(f"mold {mold['name']} extrinsics is null")
    scan = _abs(mold.get("scan_ply"))
    data["mold_name"] = mold["name"]
    data["field"] = str(mold["field"])
    data["extrinsics"] = _abs(mold["extrinsics"])
    data["scan_ply"] = scan
    data["log_dir"] = _rollout_dir(data.get("log_dir"), path)
    pose_path, pose7 = _start_pose(data.get("start_pose"))
    data["start_pose"] = pose_path
    data["start_pose7"] = pose7
    return data


def _start_pose(raw):
    """Return (absolute path or None, pose7 or None).

    A missing file raises. pose7: null is the untaught placeholder and does not raise.
    """
    if raw is None or raw == "":
        return None, None
    path = Path(str(raw))
    if not path.is_file():
        alt = REPO / path
        if alt.is_file():
            path = alt
    if not path.is_file():
        raise RuntimeError(f"start_pose file missing: {raw}")
    body = _as_dict(path)
    if "pose7" not in body:
        raise RuntimeError(f"{path} missing pose7")
    pose = body["pose7"]
    if pose is None:
        return str(path), None
    values = [float(v) for v in pose]
    if len(values) != 7:
        raise RuntimeError(f"{path} pose7 has {len(values)} values, need 7")
    return str(path), values


def _rollout_dir(raw, launch_path: Path) -> str:
    """log_dir, or /mnt/data/umidata/ft/vtevy/rollouts/<launch yaml stem>."""
    if raw:
        return str(Path(str(raw)))
    return f"/mnt/data/umidata/ft/vtevy/rollouts/{launch_path.stem}"


def reject_ffs_without_depth(cfg: dict, shape_meta: dict) -> None:
    obs = (shape_meta or {}).get("obs") or {}
    if cfg["ffs_depth"] and "depth_0" not in obs:
        raise RuntimeError("ffs_depth is true and shape_meta has no depth_0")


def _set(name: str, value) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = str(value)


def _flag(on: bool) -> str:
    return "1" if on else "0"


def apply(cfg: dict) -> None:
    """Publish flags. Does not import the runner.

    The control-log directory is set here, before main() imports the runner.
    """
    os.environ["PYRITE_CONTROL_LOG_FOLDERS"] = str(cfg["log_dir"])
    os.environ["UMIFT_RUN_DIR"] = str(cfg["log_dir"])
    if cfg["mode"] == "r1rel_local":
        os.environ["UMIFT_R1REL_LOCAL"] = "1"
        os.environ.pop("UMIFT_V4_FIELD", None)
    else:
        os.environ["UMIFT_V4_FIELD"] = "1"
        os.environ.pop("UMIFT_R1REL_LOCAL", None)
    os.environ["UMIFT_CKPT_PATH"] = cfg["checkpoint"]
    os.environ["UMIFT_MOLD_FIELD"] = cfg["field"]
    os.environ["UMIFT_R1REL_LOCAL_FIELD"] = cfg["field"]
    os.environ["UMIFT_WORKCELL_EXTRINSICS"] = cfg["extrinsics"]
    os.environ["UMIFT_FFSA_DEPTH"] = _flag(bool(cfg["ffs_depth"]))
    os.environ["UMIFT_VT_CLAMP"] = _flag(bool(cfg["clamp"]["enabled"]))
    os.environ["UMIFT_VT_LATERAL_MODE"] = str(cfg["clamp"]["mode"])
    _set("UMIFT_VT_MAX_LATERAL_MM", cfg["clamp"]["lateral_mm"])
    _set("UMIFT_VT_MAX_DEPTH_MM", cfg["clamp"]["depth_mm"])
    _set("UMIFT_VT_MAX_HOVER_MM", cfg["clamp"]["hover_mm"])
    _set("UMIFT_VT_MAX_LATERAL_ACCUM_MM", cfg["clamp"]["accum_mm"])
    _set("UMIFT_VT_DEMO_PATH", cfg["clamp"]["demo_path"])
    os.environ["UMIFT_HIST_STIFFNESS"] = _flag(bool(cfg["hist_stiffness"]))
    os.environ["UMIFT_TANGENTIAL_STIFFNESS"] = str(cfg["tangential_stiffness"])
    _set("UMIFT_STIFFNESS_FLOOR", cfg["stiffness_floor"])
    _set("UMIFT_STIFFNESS_MAX", cfg["stiffness_max"])
    os.environ["UMIFT_FOLLOW_SEED_TCP"] = _flag(bool(cfg["follow_seed_tcp"]))
    os.environ["UMIFT_FOLLOW_JUMP_GUARD"] = _flag(bool(cfg["follow_jump_guard"]))
    os.environ["UMIFT_FOLLOW_MAX_STEP_DEG"] = str(cfg["follow_max_step_deg"])
    _set("UMIFT_FOLLOW_OMEGA_DEG_S", cfg["follow_omega_deg_s"])
    os.environ["UMIFT_PACKER_INCREMENTAL"] = _flag(bool(cfg["packer_incremental"]))
    os.environ["UMIFT_EXEC_HORIZON"] = str(int(cfg["exec_horizon"]))
    os.environ["UMIFT_ENSEMBLE"] = _flag(bool(cfg["ensemble"]))
    os.environ["UMIFT_SLOW_DOWN_FACTOR"] = str(cfg["slow_down_factor"])
    if cfg["mode"] == "r1rel_local":
        from surface.backends.hardware.r1rel_local import install_postprocess

        install_postprocess()


def git_meta() -> dict:
    def out(*args):
        proc = subprocess.run(
            ["git", "-C", str(REPO), *args],
            check=False,
            capture_output=True,
            text=True,
        )
        return proc.returncode, proc.stdout.strip()

    code, commit = out("rev-parse", "HEAD")
    _, branch = out("rev-parse", "--abbrev-ref", "HEAD")
    dirty = out("diff", "--quiet")[0] != 0 or out("diff", "--cached", "--quiet")[0] != 0
    return {
        "commit": commit if code == 0 else "unknown",
        "branch": branch,
        "dirty": dirty,
    }


def stage_record(cfg: dict) -> Path:
    """Write the resolved yaml and launch_meta.json. The runner copies both."""
    tmp = Path(tempfile.mkdtemp(prefix="umift_launch_"))
    resolved = tmp / "launch_resolved.yaml"
    meta = tmp / "launch_meta.json"
    OmegaConf.save(OmegaConf.create(cfg), resolved)
    meta.write_text(json.dumps(git_meta(), indent=2) + "\n")
    os.environ["UMIFT_LAUNCH_RESOLVED"] = str(resolved)
    os.environ["UMIFT_LAUNCH_META"] = str(meta)
    return tmp


def applied_scan_ply() -> str | None:
    """Scan the staged launch yaml names. None leaves the runner default."""
    path = os.environ.get("UMIFT_LAUNCH_RESOLVED", "").strip()
    if not path:
        return None
    ply = _as_dict(Path(path)).get("scan_ply")
    return str(ply) if ply else None


def file_sha256(path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Hash a file in chunks. The default chunk is 8 MB."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def write_launch_record(log_dir) -> None:
    """Copy the staged launch yaml into the run directory, once.

    A second call for the same run leaves the existing files in place.
    """
    src = os.environ.get("UMIFT_LAUNCH_RESOLVED", "").strip()
    meta = os.environ.get("UMIFT_LAUNCH_META", "").strip()
    if not src:
        return
    dest = Path(log_dir)
    if dest.exists() and not dest.is_dir():
        raise RuntimeError(f"refusing to overwrite log {dest}")
    marker = dest / "launch_resolved.yaml"
    if marker.is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    if marker.is_file():
        return
    shutil.copy(src, marker)
    if meta and not (dest / "launch_meta.json").exists():
        shutil.copy(meta, dest / "launch_meta.json")


def allocate_episode_dir(run_dir) -> Path:
    """Create <run>/ep_NNN at the next free index. Never reuses one."""
    root = Path(run_dir)
    if root.exists() and not root.is_dir():
        raise RuntimeError(f"refusing to overwrite log {root}")
    root.mkdir(parents=True, exist_ok=True)
    for index in range(10000):
        dest = root / f"ep_{index:03d}"
        if dest.exists():
            continue
        try:
            dest.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise RuntimeError(f"refusing to overwrite log {dest}") from exc
        return dest
    raise RuntimeError(f"no free episode folder under {root}")


def prepare_episode_log(run_dir) -> Path:
    """Write the launch record once, then the next episode folder.

    Call this before any motion command. An existing episode folder is skipped.
    """
    root = Path(run_dir)
    if root.exists() and not root.is_dir():
        raise RuntimeError(f"refusing to overwrite log {root}")
    write_launch_record(root)
    return allocate_episode_dir(root)


def compare_log(cfg: dict, log_path: str) -> tuple[list[str], list[str]]:
    """Return (mismatches, notes). Notes are flags the log does not store."""
    import numpy as np
    import zarr

    group = zarr.open(log_path, mode="r")
    attrs = dict(group.attrs)
    bad = []
    notes = []

    def need(key):
        if key not in attrs:
            notes.append(f"log has no {key}")
            return None
        return attrs[key]

    hist = need("hist_stiffness")
    if hist is not None and bool(hist) != bool(cfg["hist_stiffness"]):
        bad.append(f"hist_stiffness log={hist} launch={cfg['hist_stiffness']}")
    horizon = need("sparse_execution_horizon")
    if horizon is not None and int(horizon) != int(cfg["exec_horizon"]):
        bad.append(f"exec_horizon log={horizon} launch={cfg['exec_horizon']}")
    ens = need("enable_ensemble_chunking")
    if ens is not None and bool(ens) != bool(cfg["ensemble"]):
        bad.append(f"ensemble log={ens} launch={cfg['ensemble']}")
    decay = need("ensemble_decay_m")
    if decay is not None and abs(float(decay) - float(cfg["ensemble_decay_m"])) > 1e-9:
        bad.append(f"ensemble_decay_m log={decay} launch={cfg['ensemble_decay_m']}")
    field = need("mold_aware_field_npz")
    if field is not None and str(field) != cfg["field"]:
        bad.append(f"field log={field} launch={cfg['field']}")
    floor = need("stiffness_floor_enabled")
    if floor is not None and bool(floor) != (cfg["stiffness_floor"] is not None):
        bad.append(f"stiffness_floor log={floor} launch={cfg['stiffness_floor']}")
    dt = need("decode_dt_s")
    if dt is not None:
        expect = (1.0 / 15.0) * float(cfg["slow_down_factor"])
        if abs(float(dt) - expect) > 1e-6:
            bad.append(f"decode_dt_s log={dt} launch={expect}")
    ckpt = need("ckpt_path")
    if ckpt is not None and not str(ckpt).endswith(Path(cfg["checkpoint"]).name):
        bad.append(f"ckpt log={ckpt} launch={cfg['checkpoint']}")

    laterals = []
    raw_laterals = []
    depths = []
    drifts = []
    excess = []
    accum = False
    for key in group.keys():
        if not str(key).startswith("horizon_"):
            continue
        action = group[key].get("action")
        if action is None:
            continue
        if "vt_accum_drift_m" in action:
            accum = True
            drifts.append(np.asarray(action["vt_accum_drift_m"], dtype=np.float64)[:1])
            excess.append(np.asarray(action["vt_accum_excess_m"], dtype=np.float64)[:1])
        if "vt_lateral_clamped_m" in action:
            laterals.append(np.asarray(action["vt_lateral_clamped_m"], dtype=np.float64))
        if "vt_lateral_raw_m" in action:
            raw_laterals.append(np.asarray(action["vt_lateral_raw_m"], dtype=np.float64))
        if "vt_depth_clamped_m" in action:
            depths.append(np.asarray(action["vt_depth_clamped_m"], dtype=np.float64))
    want_accum = cfg["clamp"]["mode"] == "accum"
    if accum != want_accum:
        bad.append(f"accum keys present={accum} launch mode={cfg['clamp']['mode']}")
    lateral_mm = cfg["clamp"]["lateral_mm"]
    if laterals and cfg["clamp"]["enabled"] and lateral_mm is not None:
        peak = float(np.concatenate(laterals).max())
        if peak > float(lateral_mm) / 1000.0 + 1e-6:
            bad.append(
                f"lateral_clamped_m max {peak * 1000:.3f} mm > {lateral_mm} mm"
            )
    if (
        laterals
        and raw_laterals
        and cfg["clamp"]["enabled"]
        and lateral_mm is None
        and want_accum
    ):
        if float(np.max(np.abs(np.concatenate(laterals) - np.concatenate(raw_laterals)))) > 1e-9:
            bad.append("per-step lateral changed the target; launch leaves that cap unset")
    if want_accum and cfg["clamp"]["accum_mm"] is not None and drifts:
        fired = np.abs(np.concatenate(excess)) > 1e-9
        if np.any(fired):
            implied = (
                np.abs(np.concatenate(drifts)[fired]) - np.abs(np.concatenate(excess)[fired])
            ) * 1000.0
            if float(np.max(np.abs(implied - float(cfg["clamp"]["accum_mm"])))) > 0.05:
                bad.append(
                    f"accum limit implied {float(np.median(implied)):.2f} mm "
                    f"launch {cfg['clamp']['accum_mm']} mm"
                )
    depth_mm = cfg["clamp"]["depth_mm"]
    if depths and cfg["clamp"]["enabled"] and depth_mm is not None:
        peak = float(np.concatenate(depths).max())
        limit = float(depth_mm) / 1000.0
        if peak > limit + 1e-4:
            bad.append(f"depth_clamped_m max {peak * 1000:.2f} mm > {depth_mm} mm")
    stored_scan = attrs.get("layup_eval_low_ply")
    want_scan = cfg.get("scan_ply")
    if stored_scan and want_scan and str(stored_scan) != str(want_scan):
        bad.append(f"layup_eval_low_ply {stored_scan} != launch {want_scan}")
    for label in ("follow_seed_tcp", "extrinsics", "scan_ply", "ffs_depth"):
        if label == "scan_ply" and stored_scan:
            continue
        notes.append(f"{label} is not in the control log")
    return bad, notes


def _usage() -> None:
    raise SystemExit(
        "usage: launch.py <configs/launch/name.yaml> [--resolve | --check-log PATH | --robot]"
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0].startswith("-"):
        _usage()
    cfg = resolve(args[0])
    if "--resolve" in args:
        print(OmegaConf.to_yaml(OmegaConf.create(cfg)), end="")
        return 0
    if "--check-log" in args:
        idx = args.index("--check-log")
        if idx + 1 >= len(args):
            _usage()
        bad, notes = compare_log(cfg, args[idx + 1])
        for line in notes:
            print("note:", line)
        if bad:
            for line in bad:
                print("MISMATCH:", line)
            return 1
        print("MATCH", args[idx + 1])
        return 0
    if "--robot" not in args:
        _usage()
    apply(cfg)
    stage_record(cfg)
    from umift_env_runner import main as run_robot

    run_robot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
