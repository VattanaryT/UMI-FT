---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: 2f6248a62b39f1814a9fabbc9ec76730e9f13215
status: done
artifacts:
  - /gscratch/scrubbed/vtevy/training_outputs/r1rel_local_v2_subtle_r3
---
# Empty validation set no longer builds a dataloader

**What changed:** When `get_validation_dataset()` is empty, training skips `DataLoader` and keeps an empty list. The existing `len(val_dataloader) > 0` checks already skip validation.

**Why:** Job 44020141 loaded the init checkpoint, then died at `train_diffusion_unet_image_workspace.py:192` with `num_samples=0`. The subtle fine-tune sets `val_ratio: 0`, and `get_val_mask` returns no validation episodes.

**Result / status:** Job 44021609 on gpu-l40s (`r1rel_local_v2_subtle_r3`) logged `val dataset: 0` and then `Training epoch 1`. Init checkpoint and the v4 normalizer were not rewritten.

**Repro:** `task.dataset.val_ratio=0` on the subtle fine-tune yaml.
