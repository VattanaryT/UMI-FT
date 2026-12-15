#!/usr/bin/env python3
"""Print the latest hardware and dry-run result rows.

  /usr/bin/python3 surface/viewers/results_view.py
  /usr/bin/python3 surface/viewers/results_view.py --last 20
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from surface.backends.hardware.results_table import RESULTS_CSV, RESULTS_DRY_CSV  # noqa: E402

SHOW = (
    "date",
    "run",
    "ep",
    "ckpt_sha",
    "mold",
    "contact_pct",
    "onset_sd_mm",
    "onset_ang_deg",
    "onset_pass",
    "max_force_n",
    "clamp_refusal_pct",
    "abort_trigger",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last", type=int, default=12)
    args = parser.parse_args(argv)
    for path in (RESULTS_CSV, RESULTS_DRY_CSV):
        print(path)
        rows = _tail(path, args.last)
        if not rows:
            print("  (no rows)")
            continue
        _print(rows)
    return 0


def _tail(path: Path, n: int) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-n:]


def _print(rows: list[dict]) -> None:
    width = {key: max(len(key), *(len(str(row.get(key, ""))) for row in rows)) for key in SHOW}
    print("  " + "  ".join(key.ljust(width[key]) for key in SHOW))
    for row in rows:
        print("  " + "  ".join(str(row.get(key, "")).ljust(width[key]) for key in SHOW))


if __name__ == "__main__":
    raise SystemExit(main())
