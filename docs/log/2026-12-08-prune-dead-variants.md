---
date: 2026-12-08
stream: frame
branch: prune_dead
commit: uncommitted
status: done
artifacts: []
---
# Prune dead policy variants

**What changed:** Removed the v4_nodepth runner and the v4_field task yamls, the field_v2 / v2n / v3r, heading_tilt, tilt1, and frame_continuity task yamls and sbatch files, the norgb task yamls and tests, and `fixb_hyak_transfer.sh`. Shared modules that live code still imports stayed. `v4_field_env_runner.py` stayed because the paper regression test imports it. `fixb_tilt1_dataset.py` stayed because the tilt1 checkpoint still instantiates it. `umift_oct_fixb_r4vt_causal_foot.yaml` stayed because the lift and liftos task yamls default to it. The older r1/r2/r4 yamls stayed because the generic train sbatch files still select them.

**Why:** Those variants are not on the r1rel_local or r4vt_h4s path. The tree before this commit is `archive/pre_prune_2026-12-08` (`ed2eeeb`).

**Result / status:** Not merged. Fast and slow suites run on this branch.

**Repro:** `git checkout archive/pre_prune_2026-12-08` restores the deleted files.
