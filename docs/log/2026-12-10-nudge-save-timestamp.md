---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts: []
---
# Nudge save no longer targets blue_eye

**What changed:** "Save nudged extrinsics" writes a timestamped yaml and refuses if that file exists. `layup_workcell_extrinsics_20261202_blue_eye.yaml` is now a protected name. See `surface/viewers/BUGLOG.md`.

**Why:** The button's destination was that fixed filename, so a save from any other loaded yaml replaced it.

**Result / status:** Not clicked in the viewer. The existing blue_eye file was not rewritten.

**Repro:** `pytest surface/tests/test_mold_calib_check.py -q`
