---
date: 2026-12-08
stream: frame
branch: viewer_consolidate
commit: uncommitted
status: done
artifacts: []
---
# Vat-only asset and experiment moves

**What changed:** Vat-only normalizers and indexes moved under `UMIFT_Data/surface_frames_scripts/assets/normalizers` and `assets/indexes`. Vat-only `eval/**` moved to `experiments/eval`, `offline_hw` to `experiments/offline_hw`, and the dated lift/held-out scripts to `experiments/one_off`. Path strings in Vat-only files follow. Held names, mixed files, upstream files, and `config/task` stayed put.

**Why:** Separate our experiment files from the upstream scripts tree without moving shared code.

**Result / status:** One commit on `viewer_consolidate`. Fast tests after the move. Old paths that remain are held, mixed, upstream, or historical logs.

**Repro:** `git log -1 --stat` on `viewer_consolidate`.
