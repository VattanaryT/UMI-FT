---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts: []
---
# Touch check takes a field and extrinsics

**What changed:** `touch_check.py` accepts `--field` and `--extrinsics`. Both default to the v4 field and the October extrinsics.

**Why:** Subtle and a later thin field need the same six-point check without editing the v4 defaults.

**Result / status:** Not run on the robot.

**Repro:** `python surface/backends/hardware/touch_check.py --dry-run`
