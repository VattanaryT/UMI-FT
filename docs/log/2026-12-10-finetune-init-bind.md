---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts:
  - /gscratch/scrubbed/vtevy/umidata/subtle_stringer_fixb/init/r1rel_local_v2_noaug_latest.ckpt
---
# Fine-tune init checkpoint was invisible in the container

**What changed:** `retrain_v2_klone.sbatch` bind-mounts the init checkpoint directory read-only at `/init_ckpt` and passes that path to `training.init_ckpt`.

**Why:** Jobs 44009168 and 44009968 both exited 1. `sacct` MaxRSS was about 3 GB. The traceback is `FileNotFoundError` for the host init path inside Apptainer. The script checked the file on the host, then passed that path into a container that does not mount `/gscratch`.

**Result / status:** Resubmit is a new run name. The init file and the normalizer are not replaced. 44006247 is left running.

**Repro:** `sbatch surface/jobs/hyak/retrain_v2_klone.sbatch <train yaml with init_ckpt>`
