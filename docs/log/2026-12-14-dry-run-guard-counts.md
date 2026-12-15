---
date: 2026-12-14
stream: hw
branch: hw_rollout_infra
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_noaug_bell/ep_001
  - /mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/v2_subtle_ft/ep_000
---
# Dry-run guard counts for episode 39 and episode 4

**What changed:** Offline replay of the recorded episodes through the r1rel follow, virtual-target clamp, and clamp-normal check. No robot.

**Why:** See whether the 90 N cap and the 35 mm penetration limit would fire on a real demo before a hardware run.

**Result / status:** Bell episode 39, 78 horizons (`ep_001`). Four horizons have wrist force at or above 90 N (3, 6, 13, 20). None are consecutive, so the live wrench rule would hold and not abort. Deepest signed distance is −17.7 mm. No horizon crosses −35 mm. Subtle episode 4, 86 horizons (`ep_000`). Force max 63.8 N. Deepest signed distance −11.1 mm. No 90 N and no 35 mm trip. The clamp-normal check refuses every horizon on both episodes: the smooth-sidecar normal and the raw field normal differ by about 170°.

**Repro:** `flat_launch.py surface/configs/launch_flat/v2_noaug_bell.yaml --dry-run` and `v2_subtle_ft.yaml --dry-run`.
