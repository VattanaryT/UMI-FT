---
date: 2026-12-01
stream: frame
branch: r1rel_local
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz
---
# Blue held-out field is the existing offline mesh

**What changed:** `UMIFT_MOLD_FIELD` overrides `mold_aware_field_npz` and, when `UMIFT_R1REL_LOCAL_FIELD` is unset, the packer mesh. No new field file.

**Why:** Held-out mold 1 already has a field in the blue eval fixture frame. The robot command has to select it without editing the training-mold default.

**Result / status:** sha256 `3ee025212172a70cd91ebfbc6e97e33f1c516e4a8f67f432d1cc6f4a5dde0389`. Contact TCP to that mesh, median 6.7 mm. Not yet run on the blue mold. No tag-touch extrinsics yaml is on disk.

**Repro:** `UMIFT_MOLD_FIELD=/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/field_pca_r020/fixb_field.npz`
