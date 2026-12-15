---
date: 2026-12-14
stream: hw
branch: hw_rollout_infra
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_noaug_bell
  - /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_subtle_ft
---
# Offline dry-run and tool-+z contact check

**What changed:** `flat_launch.py --dry-run` replays one recorded episode through checkpoint load, policy inference, and the r1rel follow, virtual-target clamp, and clamp-normal check. It writes `ep_*` under `rollouts/dry/` and leaves the hardware log folder uncreated. The rollout viewer draws the measured TCP, nominal chunk, virtual-target chunk, the wrench in the base frame, and signed distance. Contact angle is tool +z against the inward normal. The bell onset band is the v5 distance band, −0.2 to +4.1 mm, angle p90 25.1°.

**Why:** v4 onset distance was inflated by field dropouts. Tool +y is not the contact axis the decode holds to the surface.

**Result / status:** v5 uses the same field and October extrinsics as v4. Dry-run commands are below. Not yet run in this entry.

**Repro:**

```bash
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-hw_rollout_infra
/home/boeing/miniforge3/envs/pyrite/bin/python surface/backends/hardware/flat_launch.py \
  surface/configs/launch_flat/v2_noaug_bell.yaml --dry-run
/home/boeing/miniforge3/envs/pyrite/bin/python surface/backends/hardware/flat_launch.py \
  surface/configs/launch_flat/v2_subtle_ft.yaml --dry-run
```
