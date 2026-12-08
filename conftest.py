"""Mark tests that read datasets, checkpoints, control logs, or a GPU.

`pytest -m "not slow"` stays on synthetic checks. The marker itself is
registered in pytest.ini.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_READ = (
    "zarr.open_group",
    "zarr.open",
    "torch.load(",
    ".cuda(",
    'torch.device("cuda',
    "torch.device('cuda",
    "score_labels(",
    "replay_episode(",
    "_open_episode(",
    "instantiate(cfg.task.dataset)",
)
# Registry hashes files outside the repo. Golden checks replay real zarrs.
_EXTRA = {
    "test_registry_paths_and_shas_resolve",
    "test_golden_outputs",
    "test_seeded_paper_outputs_match_golden",
}
_DATA_ATTR = ("ZARR", "CKPT", "NPZ", "FIELD")
_DATA = ("/mnt/", "/home/boeing/data/", ".ckpt")
_PROBE = (".exists()", ".is_file()", ".is_dir()", "np.load(")


def slow_test_names(path: Path) -> set[str]:
    text = Path(path).read_text(errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return set()
    consts: set[str] = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        segment = ast.get_source_segment(text, node) or ""
        if not any(bit in segment for bit in _DATA):
            continue
        for target in node.targets:
            consts.update(_assigned(target))
    funcs: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs.append(node)
        elif isinstance(node, ast.ClassDef):
            funcs.extend(item for item in node.body if isinstance(item, ast.FunctionDef))
    segments = {node.name: ast.get_source_segment(text, node) or "" for node in funcs}
    fixtures = set()
    for node in funcs:
        for dec in node.decorator_list:
            if "fixture" in (ast.get_source_segment(text, dec) or ""):
                fixtures.add(node.name)
    slow = set(_EXTRA)
    changed = True
    while changed:
        changed = False
        for node in funcs:
            if node.name in slow:
                continue
            args = {arg.arg for arg in node.args.args}
            calls_fixture = bool(args & fixtures & slow)
            if calls_fixture or _slow_body(node, segments[node.name], consts, slow):
                slow.add(node.name)
                changed = True
    return {name for name in slow if name in segments}


def _assigned(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _assigned(elt)


def _slow_body(node: ast.FunctionDef, segment: str, consts: set[str], slow: set[str]) -> bool:
    if any(re.search(rf"\b{re.escape(name)}\s*\(", segment) for name in slow):
        return True
    tmp = ("tmp_path" in segment or "/tmp" in segment or "TemporaryDirectory" in segment) and not any(
        bit in segment for bit in _DATA
    )
    reads = [token for token in _READ if token in segment]
    if tmp:
        reads = [token for token in reads if not token.startswith("zarr.open")]
    # Live-runner imports set the checkpoint root to /mnt and pull the hardware stack.
    if "subprocess" in segment and "/mnt/" in segment:
        return True
    if reads or _passes_data(node, consts) or _probes_data_attr(node):
        return True
    used = any(re.search(rf"\b{re.escape(name)}\b", segment) for name in consts)
    return bool(used and any(token in segment for token in _PROBE))


def _probes_data_attr(node: ast.AST) -> bool:
    for call in ast.walk(node):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        if call.func.attr not in {"exists", "is_file", "is_dir"}:
            continue
        for name in ast.walk(call.func.value):
            attr = getattr(name, "attr", None) or getattr(name, "id", None)
            if isinstance(attr, str) and attr.endswith(_DATA_ATTR):
                return True
    return False


def _passes_data(node: ast.AST, consts: set[str]) -> bool:
    """A data path handed to a call. setenv only stores the string."""
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr in {"setenv", "delenv"}:
            continue
        args = list(call.args) + [keyword.value for keyword in call.keywords]
        for arg in args:
            if any(isinstance(name, ast.Name) and name.id in consts for name in ast.walk(arg)):
                return True
    return False


def pytest_collection_modifyitems(config, items):
    del config
    cache: dict[Path, set[str]] = {}
    for item in items:
        path = Path(str(item.fspath))
        if path not in cache:
            cache[path] = slow_test_names(path)
        name = getattr(item, "originalname", item.name)
        if name in cache[path]:
            item.add_marker(pytest.mark.slow)
