"""Import Vat-only surface-frames modules, and keep the fast suite pointed at the right tests."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "UMIFT_Data" / "surface_frames_scripts"
# Optional tools. A missing import here is the environment, not a broken module.
OPTIONAL = {"pymeshlab", "trimesh"}
MINE = {"Vattanary Tevy", "VattanaryT"}


def _authors_by_file() -> dict[str, set[str]]:
    out = subprocess.check_output(
        ["git", "log", "--format=AUTHOR %an", "--name-only", "--", "UMIFT_Data/surface_frames_scripts"],
        cwd=ROOT,
        text=True,
    )
    authors: dict[str, set[str]] = {}
    current = ""
    prefix = "UMIFT_Data/surface_frames_scripts/"
    for line in out.splitlines():
        if line.startswith("AUTHOR "):
            current = line[len("AUTHOR ") :]
            continue
        if not line.startswith(prefix) or not line.endswith(".py"):
            continue
        if line.count("/") != prefix.count("/"):
            continue
        authors.setdefault(line, set()).add(current)
    return authors


def _vat_modules() -> list[str]:
    present = {path.name for path in SCRIPTS.glob("*.py")}
    mine = []
    for rel, authors in _authors_by_file().items():
        name = Path(rel).name
        if name not in present or not authors or not authors <= MINE:
            continue
        mine.append(Path(rel).stem)
    return sorted(set(mine))


def test_surface_frames_modules_import():
    entries = [
        ROOT,
        ROOT / "PyriteML",
        ROOT / "PyriteML" / "multimodal_representation" / "multimodal",
        ROOT / "PyriteUtility",
        ROOT / "PyriteConfig",
        ROOT / "PyriteEnvSuites",
        ROOT / "UMIFT_Data",
        SCRIPTS,
        ROOT.parent.parent,
    ]
    code = textwrap.dedent(
        """
        import importlib, sys
        optional = set(sys.argv[2].split(",")) if sys.argv[2] else set()
        names = [name for name in sys.argv[3].split(",") if name]
        failed = []
        for name in names:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as exc:
                missing = (exc.name or "").split(".", 1)[0]
                if missing in optional:
                    continue
                failed.append(f"{name}: {exc}")
            except Exception as exc:
                failed.append(f"{name}: {type(exc).__name__}: {exc}")
        if failed:
            print("\\n".join(failed))
            raise SystemExit(1)
        """
    )
    names = _vat_modules()
    assert names, "no Vat-only surface-frames modules"
    assert "view_smooth_frame" not in names
    assert "view_oct" not in names
    env = os.environ.copy()
    env["UMIFT_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in entries)
    proc = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS), ",".join(sorted(OPTIONAL)), ",".join(names)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]


def test_slow_marker_keeps_path_and_registry_checks():
    from conftest import slow_test_names

    tests = ROOT / "UMIFT_Data" / "tests"
    registry = slow_test_names(tests / "test_dataset_registry.py")
    assert "test_registry_paths_and_shas_resolve" in registry
    assert "test_new_outputs_stay_under_outputs_root" not in registry
    moved = slow_test_names(tests / "test_moved_paths.py")
    assert moved == set()
    signs = slow_test_names(tests / "test_surface_frame_signs.py")
    assert signs == set()
    real = slow_test_names(tests / "test_surface_frame_independent.py")
    assert "test_real_mold_frames_stay_rotations_and_neighbors_stay_close" in real
    assert "test_plane_closest_point_is_straight_down" not in real
    marked = slow_test_names(tests / "verification" / "test_v4_consistency.py")
    assert "test_v4_and_v35_match_their_fields" in marked
    assert "test_golden_outputs" in slow_test_names(tests / "test_golden.py")
    replay = slow_test_names(tests / "test_replay_gt.py")
    assert "test_r1rel_chunk_before_ensemble" in replay
    assert "test_ensemble_identical_chunks_stay_put" not in replay


def test_fast_session_still_collects_the_commit_checks(request):
    items = {item.originalname: item for item in request.session.items}
    for name in (
        "test_repo_relative_paths_exist",
        "test_moved_python_compiles",
        "test_new_outputs_stay_under_outputs_root",
        "test_surface_frames_modules_import",
        "test_outward_normal_and_signed_distance",
        "test_force_along_outward_normal_is_positive",
    ):
        assert name in items
        assert items[name].get_closest_marker("slow") is None
    selected = request.config.getoption("markexpr") or ""
    if "not slow" in selected:
        assert "test_registry_paths_and_shas_resolve" not in items
        assert "test_v4_and_v35_match_their_fields" not in items
