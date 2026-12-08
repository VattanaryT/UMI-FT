---
date: 2026-12-08
stream: frame
branch: viewer_consolidate
commit: uncommitted
status: done
artifacts: []
---
# Launch log directory

**What changed:** `launch.py` takes an optional `log_dir`. `apply()` sets `PYRITE_CONTROL_LOG_FOLDERS` and `UMIFT_RUN_DIR` before the runner import. Omitted `log_dir` is `/mnt/data/umidata/ft/vtevy/rollouts/<launch yaml stem>`.

**Why:** New rollouts should land under `vtevy/rollouts` without editing `umift_env_runner.py`.

**Result / status:** `test_log_dir_defaults_under_vtevy_rollouts`. The directory is not created here.

**Repro:**

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-viewer_consolidate
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-viewer_consolidate
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate pyrite
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest UMIFT_Data/tests/test_launch_config.py -q -k 'log_dir or every_launch or unknown_key or missing_key or dec01_values'
```
