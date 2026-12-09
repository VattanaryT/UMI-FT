"""Repo-relative paths in our launch files still point at files that exist."""

from __future__ import annotations

import py_compile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VAT = {"Vattanary Tevy", "VattanaryT"}
MARKERS = ("assets/", "experiments/", "offline_hw/", "eval/")
PATH_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-")
ANCHORS = ("UMIFT_Data/", "experiments/", "offline_hw/", "assets/", "eval/")


def _vat_only(path: Path) -> bool:
    out = subprocess.check_output(
        ["git", "log", "--format=%an", "--", str(path.relative_to(ROOT))],
        cwd=ROOT,
        text=True,
    )
    authors = set(filter(None, out.splitlines()))
    return bool(authors) and authors <= VAT


def _tokens(text: str) -> set[str]:
    found = set()
    for marker in MARKERS:
        start = 0
        while True:
            i = text.find(marker, start)
            if i < 0:
                break
            j = i
            while j > 0 and text[j - 1] in PATH_CHARS:
                j -= 1
            k = i + len(marker)
            while k < len(text) and text[k] in PATH_CHARS:
                k += 1
            token = text[j:k].rstrip("/")
            start = k
            if len(token) <= len(marker):
                continue
            found.add(token)
    return found


def _repo_path(token: str) -> Path | None:
    if token.startswith(("/mnt/", "/gscratch/", "/opt/", "/tmp/", "/usr/")):
        return None
    # Absolute /home paths are recorded data locations (other checkouts,
    # registry, normalizer provenance). The move does not retarget them.
    if token.startswith("/home/"):
        return None
    token = token.lstrip("/")
    # A comment can end the path with a sentence period.
    while token.endswith((".", ",", ";", ":")) and not token.endswith(
        (".npz", ".pkl", ".yaml", ".yml", ".py", ".json", ".sh", ".md", ".sbatch")
    ):
        token = token[:-1]
    whole = ROOT / token
    if whole.exists():
        return whole
    for anchor in ANCHORS:
        at = token.find(anchor)
        if at >= 0:
            token = token[at:]
            break
    # ${SCRIPTS}/datasets/assets is cut at '{' so the token is datasets/assets.
    # SCRIPTS is the surface package. Bare assets/ comments live under datasets/.
    candidates = [ROOT / token, ROOT / "surface" / token]
    if token.startswith("assets/"):
        candidates.append(ROOT / "surface" / "datasets" / token)
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[-1]


def test_repo_relative_paths_exist():
    files = [path for path in ROOT.rglob("*.sbatch") if _vat_only(path)]
    files += list(ROOT.rglob("*.sh"))
    files += list((ROOT / "surface/configs").rglob("*.yaml"))
    files.append(ROOT / "surface/datasets/registry.yaml")
    missing = []
    for path in files:
        if ".git" in path.parts or not path.is_file():
            continue
        for token in _tokens(path.read_text(errors="replace")):
            resolved = _repo_path(token)
            if resolved is not None and not resolved.exists():
                missing.append(f"{path.relative_to(ROOT)}: {token}")
    assert not missing, "\n".join(missing)


def test_moved_python_compiles():
    moved = sorted((ROOT / "surface").rglob("*.py"))
    assert moved, "no moved python under surface/"
    for path in moved:
        py_compile.compile(str(path), doraise=True)
