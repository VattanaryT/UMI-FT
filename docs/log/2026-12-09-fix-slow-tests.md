---
date: 2026-12-09
stream: frame
branch: fix_slow_tests
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/vtevy/eval/thin_heldout
  - surface/tests/golden/runner_causal_foot_17d898a.npz
---
# Fix the three slow-suite failures

**What changed:** Registry extrinsics and mold paths now point at this repo (`9795bfd`). `test_golden_outputs` compares `runner_causal_foot_17d898a.npz` and leaves the pre-`17d898a` capture in place (`90fc284`). The thin roundtrip reads `thin_heldout` from the registry; the zarrs were copied to `/mnt/data/umidata/ft/vtevy/eval/thin_heldout`.

**Why:** The retrain_v2 worktree is gone, the 5 N·s/m damper in `17d898a` made the old causal-foot golden stale, and the thin zarrs were only on a gitignored leftover path.

**Result / status:** Slow suite run after these commits.

**Repro:** `python -m pytest -m slow -q` from this checkout with the pyrite env.
