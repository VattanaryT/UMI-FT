---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts:
  - surface/configs/train/r1rel_local_v2_subtle.yaml
  - /mnt/data/umidata/ft/training_outputs/r1rel_local_v2/latest.ckpt
---
# Subtle fine-tune, not submitted

**What changed:** Train yaml for a fine-tune of `r1rel_local_v2` noaug latest on all 6 subtle episodes. The normalizer stays the v4 base pickle. Learning rate is 3e-5, warmup 40 steps, 30 epochs, no validation split, top-2 by train loss plus latest. The sbatch reads those keys when they are present. Nothing was copied to Hyak and no job was submitted.

**Why:** The base val loss was 0.031 at epoch 25 and 0.030 at epoch 40, so the fast drop was over. Open-loop xyz on v5 still moved from 72 mm at epoch 40 to 61 mm at epoch 195. Thirty epochs at one-tenth of the base rate is a short adaptation on about 2700 windows, not another 200-epoch run. The base warmup is 2000 steps, which would cover this whole run, so warmup is one epoch.

**Result / status:** Waiting for a go before tar, rsync, and sbatch. A later repeat will swap `init_ckpt` for the job 44006247 checkpoint.

**Repro:** `surface/configs/train/r1rel_local_v2_subtle.yaml` with `surface/jobs/hyak/retrain_v2_klone.sbatch`. The cluster copy of the yaml needs this commit's hash in `commit:` before sbatch.
