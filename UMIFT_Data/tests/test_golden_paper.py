"""Recompute the seeded paper outputs and compare them to the saved goldens."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from golden_paper import CASES, GOLDEN, case_ready  # noqa: E402


def _env(root: str) -> dict:
    env = os.environ.copy()
    env["UMIFT_ROOT"] = root
    env["PYTHONPATH"] = ":".join(
        [
            f"{root}/PyriteML",
            f"{root}/PyriteML/multimodal_representation/multimodal",
            f"{root}/PyriteUtility",
            root,
            f"{root}/UMIFT_Data/surface_frames_scripts",
            "/home/boeing/umi_ft_ws",
            str(HERE),
        ]
    )
    env.pop("GOLDEN_MAX", None)
    return env


def test_seeded_paper_outputs_match_golden():
    root = os.environ.get("UMIFT_ROOT", "")
    if not root:
        pytest.skip("UMIFT_ROOT is unset")
    ready = []
    for name in CASES:
        path = GOLDEN / f"{name}.npz"
        assert path.is_file(), f"missing golden {path}"
        if case_ready(name):
            ready.append(name)
    if not ready:
        pytest.skip("this checkout does not have the paper decode yet")
    code = (
        "import os,sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        "import golden_paper as g\n"
        "name=sys.argv[1]\n"
        "g.compare(name, g.evaluate(name))\n"
        "print('GOLDEN_OK', name)\n"
    )
    py = sys.executable
    for name in ready:
        proc = subprocess.run(
            [py, "-c", code, name],
            env=_env(root),
            cwd="/tmp",
            text=True,
            capture_output=True,
        )
        assert proc.returncode == 0, f"{name} golden mismatch\n{proc.stdout}\n{proc.stderr}"
