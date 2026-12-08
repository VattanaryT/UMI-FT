---
date: 2026-12-08
stream: frame
branch: viewer_consolidate
commit: uncommitted
status: done
artifacts: []
---
# Dataset registry outputs root

**What changed:** `UMIFT_Data/datasets/registry.yaml` gained `outputs_root: /mnt/data/umidata/ft/vtevy`, `owner: vtevy`, and `existing` for the seven shared paths. The `stringer_v4` row is `existing: true` because its zarr is not under those seven. Nothing was moved.

**Why:** New dataset paths should land under `vtevy` unless they are marked as already shared.

**Result / status:** `test_new_outputs_stay_under_outputs_root`. `r1rel_local_v2` is listed and is not on disk yet. The sha test does not walk `existing`.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_consolidate
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_consolidate
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_dataset_registry.py::test_new_outputs_stay_under_outputs_root -q
```
