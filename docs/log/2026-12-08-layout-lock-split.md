---
date: 2026-12-08
stream: frame
branch: viewer_consolidate
commit: uncommitted
status: done
artifacts: []
---
# Split the viewer layout lock

**What changed:** `viewers/layout_lock.py` loads `viewers/layout_spec.yaml` and compares. Probe keys (`attr`, `fn`, `html_assign`, `error_contains`, `source_has`) moved into the spec. The source reader is `viewers/layout_extract.py`. It was not shortened.

**Why:** The lock module was a catalog plus a reader. The catalog belongs in the spec.

**Result / status:** Layout and port tests: 7 passed. `layout_lock.py` is 140 lines. After parity is confirmed and the old viewers are retired, remove their probes and have `dataset_viewer`, `eval_viewer`, and `calibration_viewer` declare panel and control ids explicitly so the extractor can shrink. Do not refine `layout_extract.py` before that.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_consolidate
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_consolidate
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_viewer_ports.py UMIFT_Data/tests/test_viewer_layout_lock.py -q
```
