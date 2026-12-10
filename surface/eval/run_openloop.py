"""Score one checkpoint on every eval set in the open-loop protocol.

  python -m surface.eval.run_openloop --ckpt <path>

Reuses surface.eval.export_openloop. Appends one results row per eval set
and horizon. Protocol v2 writes the full chunk and the first 6 executed
steps. Refuses when the protocol file no longer matches existing rows of
the same protocol_version.
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

from surface.eval.export_openloop import EXPORT_ROOT, epoch_from_name, main as export_main
from surface.eval.protocol import (
    NORMALIZER_DIR,
    RESULTS_PATH,
    ProtocolError,
    append_results,
    assert_can_append,
    eval_set_name,
    format_metrics,
    horizon_limits,
    load_protocol,
    read_results,
    score_episodes,
)

_SHA = re.compile(r"[0-9a-f]{64}")


def _ckpt_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        return archive.read("archive/data.pkl").decode("latin1")


def ckpt_fields(path: Path) -> dict:
    text = _ckpt_text(path)
    git = "unavailable:no-git-dir"
    marker = text.find("git_rev")
    if marker >= 0:
        sha = _SHA.search(text[marker : marker + 200])
        if sha:
            git = sha.group(0)
    dataset = ""
    for match in re.finditer(r"(/\S+acp_replay_buffer\.zarr)", text):
        dataset = match.group(1)
        break
    normalizer_sha = ""
    sha_at = text.find("action_normalizer_sha256")
    if sha_at >= 0:
        found = _SHA.search(text[sha_at : sha_at + 800])
        if found:
            normalizer_sha = found.group(0)
    epoch = epoch_from_name(path)
    if epoch is None:
        epoch = _stored_epoch(text)
    return {
        "run_name": path.parent.name,
        "epoch": "" if epoch is None else str(epoch),
        "training_dataset": dataset,
        "git_commit": git,
        "normalizer_sha256": normalizer_sha,
    }


def _stored_epoch(text: str) -> int | None:
    """Last BININT1 after a nested PROTO 4 in the checkpoint pickle."""
    raw = text.encode("latin1")
    last = None
    start = 0
    needle = b"\x80\x04K"
    while True:
        at = raw.find(needle, start)
        if at < 0 or at + 4 >= len(raw):
            break
        last = raw[at + 3]
        start = at + 3
    return None if last is None else int(last)


def normalizer_file(sha: str) -> Path:
    if not sha:
        raise ProtocolError("checkpoint has no action_normalizer_sha256")
    named = [path for path in NORMALIZER_DIR.glob("*.pkl") if sha[:12] in path.name]
    if len(named) == 1 and _file_sha(named[0]) == sha:
        return named[0]
    hashed = [path for path in NORMALIZER_DIR.glob("*.pkl") if _file_sha(path) == sha]
    if len(hashed) == 1:
        return hashed[0]
    raise ProtocolError(f"no local normalizer with sha {sha}")


def _file_sha(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def export_set(ckpt: Path, spec: dict, doc: dict, out: Path, fields: dict) -> None:
    argv = [
        "--role",
        "r1rel",
        "--ckpt",
        str(ckpt),
        "--val-loss",
        "0",
        "--dataset",
        spec["dataset"],
        "--normalizer",
        str(normalizer_file(fields["normalizer_sha256"])),
        "--field",
        spec["field"],
        "--long-dt",
        spec["long_dt"],
        "--episodes",
        *[str(episode) for episode in spec["episodes"]],
        "--query-stride",
        str(int(doc["query_stride"])),
        "--exec-horizon",
        str(int(doc["robot_executes"])),
        "--out",
        str(out),
    ]
    if fields["epoch"] != "":
        argv[6:6] = ["--checkpoint-epoch", fields["epoch"]]
    code = export_main(argv)
    if code not in (0, None):
        raise ProtocolError(f"export_openloop exited {code}")


def run(ckpt: Path, results: Path = RESULTS_PATH, eval_sets: list[str] | None = None) -> list[dict]:
    ckpt = ckpt.resolve()
    if not ckpt.is_file():
        raise ProtocolError(f"missing checkpoint {ckpt}")
    doc = load_protocol()
    fields = ckpt_fields(ckpt)
    rows = read_results(results)
    selected = doc["eval_sets"].items()
    if eval_sets:
        unknown = [name for name in eval_sets if name not in doc["eval_sets"]]
        if unknown:
            raise ProtocolError(f"unknown eval set {unknown}")
        selected = [(name, doc["eval_sets"][name]) for name in eval_sets]
    planned = []
    for name, spec in selected:
        for horizon, limit in horizon_limits(doc):
            label = eval_set_name(name, horizon)
            digest = assert_can_append(doc, rows, str(ckpt), label)
            planned.append((name, spec, limit, label, digest))
            rows.append({
                "ckpt": str(ckpt),
                "eval_set": label,
                "protocol_version": str(doc["protocol_version"]),
                "protocol_sha256": digest,
            })
    exported = set()
    written = []
    for name, spec, limit, label, digest in planned:
        out = EXPORT_ROOT / f"protocol_v{doc['protocol_version']}" / name / ckpt.parent.name / ckpt.name
        if name not in exported and not (out / "report.json").is_file():
            export_set(ckpt, spec, doc, out, fields)
        exported.add(name)
        metrics = format_metrics(score_episodes(out, doc, executed_steps=limit))
        written.append({
            "ckpt": str(ckpt),
            "run_name": fields["run_name"],
            "epoch": fields["epoch"],
            "training_dataset": fields["training_dataset"],
            "git_commit": fields["git_commit"],
            "protocol_version": str(doc["protocol_version"]),
            "protocol_sha256": digest,
            "eval_set": label,
            **metrics,
        })
    append_results(results, written)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--eval-set", action="append", default=None)
    args = parser.parse_args(argv)
    try:
        written = run(args.ckpt, args.results, eval_sets=args.eval_set)
    except ProtocolError as exc:
        raise SystemExit(str(exc)) from exc
    for row in written:
        print(
            f"{row['eval_set']} xyz {row['xyz_mm']} rot {row['rot_deg']} "
            f"vt {row['vt_mm']} stiff {row['stiffness']} press {row['press_n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
