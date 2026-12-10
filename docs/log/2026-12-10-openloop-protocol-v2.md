---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts:
  - surface/eval/results/openloop.csv
  - /mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr
  - /mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz
---
# Open-loop protocol v2

**What changed:** Protocol version 2 is appended beside version 1. Each of the 14 existing checkpoint rows is scored again on the full chunk and on the first 6 executed steps. Version 1 rows are unchanged.

**Why:** The published table averaged every valid step. The robot only executes the first 6, so both numbers need to sit in the same file.

**Result / status:** v5 noaug latest stays xyz 61.21 mm on the full chunk and is 17.38 mm on the first 6 steps (press 15.70 N and 12.18 N). On that full-chunk contact mask the label press k·|VT−nominal| is median 36.10 N, p95 54.68 N. Measured F·n on the same steps is median 33.06 N, p95 65.52 N. The 16 N press MAE is the prediction error against a label that already matches the measured normal force.

Subtle stringer was not scored. Zarr `/mnt/data/umidata/ft/datasets/blue_stringer_evals/acp_replay_buffer.zarr` has episodes 0–5, none dropped. Field `field_pca_r020/fixb_field.npz` exists (sha `3ee025212172a70cd91ebfbc6e97e33f1c516e4a8f67f432d1cc6f4a5dde0389`). Registration is point-to-plane ICP, best candidate identity, RMS 11.33 mm. The zarr has no `mold_R_follow_0`, so the scorer cannot run, and no labels were built.

Hyak job 44006247 was still PENDING, with no checkpoints, so those rows are not in the csv.

**Repro:** `python -m surface.eval.run_openloop --ckpt <path>`
