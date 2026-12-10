---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/training_outputs/r1rel_local_v2_subtle_ft/latest.ckpt
---
# Subtle fine-tune launch yaml

**What changed:** New launch `surface/configs/launch/r1rel_local_v2_subtle_ft_subtle.yaml`. Same subtle field and blue_eye extrinsics as `r1rel_local_v2_noaug_subtle.yaml`. Checkpoint is the pulled `latest.ckpt`.

**Why:** Job 44021609 finished. `save_last_ckpt` wrote `latest.ckpt` at epoch 25 (3,047,965,484 bytes, same size as `epoch=0025-train_loss=0.025.ckpt`). Top-k used `train_loss`, not `val_loss`.

**Result / status:** The file loads. `action_normalizer_sha256` is `3b4a0a0fe7468c1e63171dd59b865fb675366613c80c062747944cb68d3cf667`. Not run on the robot.

**Repro:** `python surface/backends/hardware/launch.py configs/launch/r1rel_local_v2_subtle_ft_subtle.yaml --resolve`
