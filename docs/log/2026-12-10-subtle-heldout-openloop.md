---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts:
  - surface/eval/results/openloop.csv
  - /mnt/data/umidata/ft/open_loop_exports/protocol_v2/subtle_heldout
---
# Subtle held-out open-loop

**What changed:** Protocol v2 gains eval set `subtle_heldout` (episodes 0–5, full chunk and the first 6 steps). The seven checkpoints behind the existing table were scored on it before any fine-tune. Those rows are not pooled with v4 or v5.

**Why:** The blue mold is the held-out shape. The base policies need a number on it before a fine-tune moves them.

**Result / status:** 668 queries, all 6 episodes. v2 noaug latest full chunk is xyz 130.62 mm, rot 14.01 deg, VT 274.71 mm, stiffness 462.4, press 21.98 N. The first 6 steps are xyz 37.26 mm, rot 6.54 deg, VT 172.26 mm, stiffness 421.1, press 19.07 N. Version 1 rows are unchanged. The version 2 hash column was updated so it matches the file after the eval set was added; the v4 and v5 metrics were not recomputed.

**Repro:** `python -m surface.eval.run_openloop --ckpt <path> --eval-set subtle_heldout`
