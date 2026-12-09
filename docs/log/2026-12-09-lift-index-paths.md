---
date: 2026-12-09
stream: frame
branch: fix_lift_paths
commit: uncommitted
status: done
artifacts:
  - surface/datasets/assets/indexes/lift_isolated_ends.npz
  - surface/datasets/assets/indexes/lift_isolated_ends_sv4b.npz
  - surface/tests/golden/lift_indexes.npz
---
# Point lift configs at the tracked indexes

**What changed:** liftos, sv4b, sv4b_lift, and sv4b_lift_holdaug now load `surface/datasets/assets/indexes/lift_isolated_ends.npz` and `lift_isolated_ends_sv4b.npz`. liftos_h24 inherits the liftos path. The five batches are in a new golden, `lift_indexes.npz`.

**Why:** the yaml paths pointed at deleted worktrees, so golden recording skipped those five.

**Result / status:** all five instantiate and record. Existing golden npz files were left in place.

**Repro:** `python -m pytest surface/tests/test_golden.py::test_golden_outputs -q --tb=line`
