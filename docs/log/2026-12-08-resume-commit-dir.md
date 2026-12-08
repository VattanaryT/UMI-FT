---
date: 2026-12-08
stream: frame
branch: surface_frame
commit: dce5eaa9e298396cf7baee3c86b8f3932b400311
status: done
artifacts: []
---
# Resume r1rel v2 from the commit directory

**What changed:** `RUN_TITLE` is `${RUN_NAME}_${COMMIT:0:7}`. After the EMA wrapper is built, `optimization_step` is set to `global_step`. The consistency gate fails only outside ±8 mm or when contact F·n < 0 exceeds 30%, and it still prints the ±3 mm count. `touch_check.py` plans six hovers on the v4 field with the October extrinsics. It was not run.

**Why:** A resubmit used the Slurm job id, so it opened a new directory and a new wandb run. A fresh EMA step counter also copies the live weights over the restored average. The ±3 mm check is a report, not the filter.

**Result / status:** Local train yamls stay at `commit: uncommitted`. The archived copies carry the hash of the commit that contains this note. v4 gate: pass 54, fail 0, excluded 3 of 57, within ±3 mm 44. v3.5 r1rel: pass 48, fail 0, excluded 2 of 50, within ±3 mm 36.

**Repro:** resubmit `retrain_v2_klone.sbatch` with the same yaml path under the new archive. A second submit of that command resumes. Dry-run the touch check with `python UMIFT_Data/surface_frames_scripts/touch_check.py --dry-run` from the geodude venv. Do not start `--run` from this note.
