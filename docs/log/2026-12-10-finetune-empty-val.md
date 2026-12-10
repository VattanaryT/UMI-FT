---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts: []
---
# Empty validation set no longer builds a dataloader

**What changed:** When `get_validation_dataset()` is empty, training skips `DataLoader` and keeps an empty list. The existing `len(val_dataloader) > 0` checks already skip validation.

**Why:** Job 44020141 loaded the init checkpoint, then died at `train_diffusion_unet_image_workspace.py:192` with `num_samples=0`. The subtle fine-tune sets `val_ratio: 0`, and `get_val_mask` returns no validation episodes.

**Result / status:** Resubmit still to be confirmed past the first epoch.

**Repro:** `task.dataset.val_ratio=0` on the subtle fine-tune yaml.
