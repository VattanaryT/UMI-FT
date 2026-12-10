---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts:
  - surface/eval/results/openloop.csv
  - /mnt/data/umidata/ft/open_loop_exports/v5_r1rel_e200
  - /mnt/data/umidata/ft/open_loop_exports/v4_r1rel_e200
---
# Open-loop protocol v1

**What changed:** `surface/eval/openloop_protocol.yaml` locks the v5 and v4 val episodes, stride 4, and contact at 8 N. `python -m surface.eval.run_openloop --ckpt` appends rows and refuses a changed eval set until `protocol_version` is bumped. Results are in `surface/eval/results/openloop.csv`.

**Why:** The v1 e200 and v2 checkpoints need one scoring rule so later policies append to the same table.

**Result / status:** Backfilled 14 rows. v5 noaug latest stays xyz 61.21 mm, rot 10.58 deg, VT 174.13 mm, stiffness 101.4. Press, k times the VT-to-nominal offset, is 15.70 N on that row. The robot executes the first 6 steps; the contact average is every valid step, matching that table.

**Repro:** `python -m surface.eval.run_openloop --ckpt <path>`
