---
date: 2026-12-08
stream: frame
branch: viewer_consolidate
commit: uncommitted
status: done
artifacts: []
---
# Three consolidated viewers

**What changed:** Added `viewers/dataset_viewer.py` (8770), `viewers/eval_viewer.py` (8771), `viewers/calibration_viewer.py` (8083), and `viewers/plots.py`. Locked them in `viewers/layout_spec.yaml` and `viewers/ports.yaml`. Old viewers are still there. `view_smooth_frame.py` was not edited.

**Why:** One dataset page, one eval page, and one calibration page, with offline figures in a module that does not listen.

**Result / status:** Parity approved. Layout lock and port registry: 6 passed. Old viewers stay. `view_smooth_frame.py` was already broken before this change: its anchor still expects view_oct's r1rel series to end at `dR deg` then `];`, and view_oct now continues with `.concat(labelStages(...))`. It was not patched. The lock still records `blocked: true`. File moves stay on hold until the v4 retrain commit lands.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_consolidate
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_consolidate
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_viewer_ports.py UMIFT_Data/tests/test_viewer_layout_lock.py -q
```
