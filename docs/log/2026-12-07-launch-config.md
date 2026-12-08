---
date: 2026-12-07
stream: frame
branch: launch_config
commit: uncommitted
status: done
artifacts:
  - /mnt/data/umidata/ft/training_outputs/oct_v35_h4s_r1rel_local/latest_e200.ckpt
  - /mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz
  - /mnt/data/boeing/scans/scan_20261011_161311/merged.ply
  - PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml
  - /home/boeing/data/control_log/r1rel_local_e195_trainmold/oct_v35_h4s_r1rel_local_e-1_rollout1_1796165845
  - /home/boeing/data/control_log/oct_v35_h4s_r1rel_local_e-1_rollout1_1796168206
---
# Launch yaml for the Dec 1 r1rel_local rollout

**What changed:** Added `launch.py`, `configs/launch/{base,r1rel_local_dec01,r1rel_local_dec01_accum}.yaml`, mold yamls for training / subtle / thin, `test_launch_config.py`, and task yaml `umift_oct_fixb_r1rel_local_h4s_repo.yaml` (normalizer `5dc6c3000974.pkl` in this checkout). Training mold scan is `/mnt/data/boeing/scans/scan_20261011_161311/merged.ply`. When `UMIFT_LAUNCH_RESOLVED` is set the runner reads that `scan_ply` into `layup_eval_low_ply` and writes the path on the control log. A null scan leaves the hardcoded `v4_testing/merged.ply`. The old task yaml is unchanged. `--robot` is the only path that imports the runner. Stiffness labels stay on the ACP rule: low stiffness along the force direction, k from 3000 to 200 over 2 to 8 N, 3000 elsewhere. The mold-normal `K` / `K⁻¹f` proposal is dropped.

**Why:** One resolved config for the Dec 1 train-mold rollout, with a null mold field raising instead of falling through to a hardcoded path, and the recorded scan matching the ply that would be used.

**Result / status:** `test_launch_config.py` 14 passed. `launch.py --check-log` matches 1796165845 to `r1rel_local_dec01.yaml` and 1796168206 to `r1rel_local_dec01_accum.yaml`. Follow seed is false. Training extrinsics are the October yaml. Subtle (blue) uses the later eye yaml. Thin field, extrinsics, and scan are null. Suite: 348 passed, 1 skipped, 1 failed (`test_golden_outputs`). `runner_causal_foot` (`gt_x` max abs 0.120 m, `gt_force` max abs 41.6 N) is a stale golden from the decode change after `fa80615` (`n_out`, hop and tcp carry in `decode_chunk`). Not re-recorded. The same failure also misses `batch_umift_oct_fixb_r4vt_h4s` on four stems. `test_vt_accum.py` restores the clamp env so it no longer leaks into `test_vt_clamp.py`. Robot not run.

**Repro:**
```bash
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-launch_config
python UMIFT_Data/surface_frames_scripts/launch.py configs/launch/r1rel_local_dec01.yaml --resolve
python UMIFT_Data/surface_frames_scripts/launch.py configs/launch/r1rel_local_dec01.yaml --check-log <control_log>
python UMIFT_Data/surface_frames_scripts/launch.py configs/launch/r1rel_local_dec01_accum.yaml --check-log <control_log>
# hardware, not run here:
# python UMIFT_Data/surface_frames_scripts/launch.py configs/launch/r1rel_local_dec01.yaml --robot
```
