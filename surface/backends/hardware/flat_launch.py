#!/usr/bin/env python3
"""One flat launch yaml, then the existing launch path.

  python surface/backends/hardware/flat_launch.py <yaml> --check
  python surface/backends/hardware/flat_launch.py <yaml>

--check prints the resolved config and does not start the runner.
Without it, y hands the config to launch.apply and the runner.
"""

from __future__ import annotations

import re
import sys
import time
import zipfile
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[3]
_SHA = re.compile(r"[0-9a-f]{64}")
_REQUIRED = (
    "run",
    "log_dir",
    "mode",
    "checkpoint",
    "normalizer",
    "mold",
    "start_pose",
    "base_pose",
    "clamp",
    "hist_stiffness",
    "tangential_stiffness",
    "stiffness_floor",
    "stiffness_max",
    "follow_seed_tcp",
    "follow_jump_guard",
    "follow_max_step_deg",
    "follow_omega_deg_s",
    "packer_incremental",
    "ffs_depth",
    "exec_horizon",
    "ensemble",
    "ensemble_decay_m",
    "slow_down_factor",
    "save",
    "results",
)


def _abs(value) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = REPO / path
    return path


def _sha(path: Path) -> str:
    from surface.backends.hardware.launch import file_sha256

    return file_sha256(path)


def _ckpt_normalizer_sha(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        text = archive.read("archive/data.pkl").decode("latin1")
    at = text.find("action_normalizer_sha256")
    if at < 0:
        raise RuntimeError(f"{path} has no action_normalizer_sha256")
    found = _SHA.search(text[at : at + 800])
    if not found:
        raise RuntimeError(f"{path} action_normalizer_sha256 is not a sha256")
    return found.group(0)


def load(path: Path) -> dict:
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise RuntimeError(f"{path} is not a mapping")
    if "extends" in raw:
        raise RuntimeError(f"{path} uses extends; this launcher takes one flat file")
    missing = [key for key in _REQUIRED if key not in raw]
    if missing:
        raise RuntimeError(f"{path} missing {', '.join(missing)}")
    if raw["base_pose"] != "measured":
        raise RuntimeError(
            "base_pose commanded is refused; the executor has no commanded option yet"
        )
    for key in ("zarr", "rgb", "video", "scan"):
        if key not in raw["save"]:
            raise RuntimeError(f"save.{key} is missing")
    raw["results"].setdefault("auto_append", True)
    return raw


def mold_preset(name: str) -> dict:
    """Field and extrinsics for a mold yaml. Paths are absolute."""
    path = REPO / "surface" / "configs" / "molds" / f"{name}.yaml"
    if not path.is_file():
        raise RuntimeError(f"mold preset is not a file: {path}")
    doc = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(doc, dict) or not doc.get("field") or not doc.get("extrinsics"):
        raise RuntimeError(f"{path} has no field and extrinsics")
    return {"field": str(_abs(doc["field"])), "extrinsics": str(_abs(doc["extrinsics"]))}


def resolve(raw: dict) -> dict:
    cfg = dict(raw)
    preset = mold_preset(str(raw["mold"]))
    if not raw.get("field"):
        raw["field"] = preset["field"]
    if not raw.get("extrinsics"):
        raw["extrinsics"] = preset["extrinsics"]
    for key in ("checkpoint", "normalizer", "field", "extrinsics", "start_pose", "log_dir"):
        cfg[key] = str(_abs(raw[key]))
    for label in ("checkpoint", "normalizer", "field", "extrinsics", "start_pose"):
        if not Path(cfg[label]).is_file():
            raise RuntimeError(f"{label} is not a file: {cfg[label]}")
    if Path(cfg["log_dir"]).name != str(raw["run"]):
        raise RuntimeError("log_dir name and run differ")
    if Path(cfg["log_dir"]).exists():
        raise RuntimeError(f"log folder already exists: {cfg['log_dir']}")
    pose = OmegaConf.to_container(OmegaConf.load(cfg["start_pose"]), resolve=True)
    if not isinstance(pose, dict) or pose.get("pose7") is None:
        raise RuntimeError(f"{cfg['start_pose']} missing pose7")
    for key in ("episode", "dataset"):
        if not pose.get(key):
            raise RuntimeError(f"{cfg['start_pose']} missing {key}")
    cfg["start_pose7"] = [float(v) for v in pose["pose7"]]
    cfg["start_episode"] = str(pose["episode"])
    cfg["start_dataset"] = str(pose["dataset"])
    ckpt = Path(cfg["checkpoint"])
    stored = _ckpt_normalizer_sha(ckpt)
    file_sha = _sha(Path(cfg["normalizer"]))
    if stored != file_sha:
        raise RuntimeError(f"normalizer mismatch: checkpoint {stored} yaml file {file_sha}")
    cfg["normalizer_sha256"] = stored
    cfg["checkpoint_sha256"] = _sha(ckpt)
    cfg["checkpoint_mtime"] = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(ckpt.stat().st_mtime)
    )
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in args
    dry = "--dry-run" in args
    realtime = "--realtime" in args
    paths = [arg for arg in args if not arg.startswith("-")]
    if len(paths) != 1:
        raise SystemExit("usage: flat_launch.py <yaml> [--check|--dry-run] [--realtime]")
    cfg = resolve(load(_abs(paths[0])))
    cfg["realtime"] = bool(realtime and dry)
    print(OmegaConf.to_yaml(OmegaConf.create(cfg)), end="")
    print(f"[start] {cfg['start_episode']} from {cfg['start_dataset']}")
    print(f"[ckpt] {cfg['checkpoint']}")
    print(f"[ckpt] sha256={cfg['checkpoint_sha256']} mtime={cfg['checkpoint_mtime']}")
    print(f"[mold] {cfg['mold']} field={cfg['field']}")
    if dry:
        if str(REPO) not in sys.path:
            sys.path.insert(0, str(REPO))
        from surface.backends.hardware.offline_dry_run import run

        print(f"[dry-run] {run(cfg)}")
        return 0
    if check:
        return 0
    answer = input("Launch this run? [y/n] ").strip().lower()
    if answer != "y":
        print("not launched")
        return 1
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from surface.backends.hardware.launch import apply, stage_record

    apply(cfg)
    stage_record(cfg)
    runners = str(REPO / "PyriteEnvSuites" / "env_runners")
    if runners not in sys.path:
        sys.path.insert(0, runners)
    from umift_env_runner import main as run_robot

    run_robot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
