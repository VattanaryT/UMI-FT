#!/usr/bin/env python3
"""Write the current right-arm TCP as a fixture-frame start pose.

Reads RTDE receive only. Does not move the arm. Refuses if --out exists.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

KEYENCE_PY = Path("/home/boeing/keyence_scan_ws/.venv/bin/python")
ROBOT_IP = "192.168.1.2"
EXTRINSICS = REPO / "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml"


def pose_text(pose) -> str:
    values = ", ".join(f"{float(v):.8f}" for v in np.asarray(pose, dtype=float).reshape(7))
    return (
        "# Fixture-frame pose7 taught on the mold. The runner does not jog here.\n"
        "episode: taught\n"
        "dataset: live\n"
        f"pose7: [{values}]\n"
    )


def record(out: Path) -> str:
    if out.exists():
        raise SystemExit(f"{out} exists. Copy it to a new name.")
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
    from surface.eval.mold_calib_check import (
        pose7_base_to_fixture,
        read_tcp6_via_rtde,
        rotvec_to_pose7,
    )

    tcp6 = read_tcp6_via_rtde(KEYENCE_PY, ROBOT_IP)
    extrinsics = load_workcell_extrinsics(str(EXTRINSICS))
    pose = pose7_base_to_fixture(rotvec_to_pose7(tcp6), extrinsics.T_fixture_from_right_base)
    body = pose_text(pose)
    if out.exists():
        raise SystemExit(f"{out} exists. Copy it to a new name.")
    out.write_text(body)
    return body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    print(record(args.out), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
