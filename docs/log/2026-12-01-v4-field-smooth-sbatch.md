---
date: 2026-12-01
stream: frame
branch: v4_field
commit: uncommitted
status: in-progress
artifacts:
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/v4_follow_frames_smooth.npz
---
# v4 field smooth sbatch, not submitted

**What changed:** Task `umift_ss_v2_no_scan_v4_field_smooth` reads `v4_follow_frames_smooth.npz`. The sbatch reuses the extracted v4 zarr on scrubbed, keeps top-k 2 and `latest.ckpt`, and uses account cse. The runner turns on the 50 ms causal lookup when the checkpoint task name is `UMIFT-SS-V2-NO-SCAN-V4-FIELD-SMOOTH`.

**Why:** Those frames were built with the causal packer lookup. The sealed lookup would put the live frame back at the query time.

**Result / status:** Causal index test passes. Not submitted.

**Repro:** rsync the checkout and the npz, then `sbatch --account=cse --partition=gpu-l40s --time=24:00:00` the new sbatch. Do not re-extract the zarr.
