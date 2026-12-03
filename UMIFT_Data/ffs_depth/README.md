# Fast-FoundationStereo depth prototype

This is an offline test of [Fast-FoundationStereo](https://nvlabs.github.io/Fast-FoundationStereo/) (FFS, NVIDIA, CVPR 2026) on the D405 left/right IR pairs that the wand already records. It answers two questions:

1. Is FFS depth better than the D405's own depth on our scenes?
2. Can it produce a scanner-style heatmap of distance to the bare stringer mesh?

No new data was collected. `unified_system_controller.py` has always recorded `infrared_1` and `infrared_2` (640x480 Y8 at 15 Hz). They are in every `zarr/*_unified.zarr` under `camera/`, for `stringer_v3.5` (base) and `_dagger*`. The UMIFT converter drops them.

## Setup (one time)

FFS needs torch 2.6 and xformers, so it runs in its own conda env, `ffs`, not `pyrite`.

```bash
mkdir -p ~/third_party && cd ~/third_party && git clone https://github.com/NVlabs/Fast-FoundationStereo.git
~/miniforge3/bin/conda create -y -n ffs python=3.12
~/miniforge3/envs/ffs/bin/pip install torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu124
~/miniforge3/envs/ffs/bin/pip install -r ~/third_party/Fast-FoundationStereo/requirements.txt zarr==2.18.3 numcodecs==0.15.1 trimesh matplotlib
# weights (research license, non-commercial) from the Google Drive folder linked in the FFS readme -> weights/<model>/
```

`numcodecs` must match `pyrite` (0.15.1). Otherwise zarr 2.18 fails to import.

## Run

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-standard_bc
~/miniforge3/envs/ffs/bin/python UMIFT_Data/ffs_depth/ffs_episode.py \
  --dataset-dir /mnt/data/umidata/ft/datasets/stringer_v3.5_dagger --episodes 1 3 9
# geometry-only rerun (cached disparity, no network): add --reuse-disp
```

Outputs go to `/mnt/data/umidata/ft/ffs_depth_proto/<dataset>/ep<NNN>_<stem>/`. That folder has the zarr with the depth maps, the distance maps and the live heatmap, plus synced MP4s, episode heatmaps (FFS and native), the fused cloud, and `stats.json`. The episode review tool picks the folder up automatically (`--ffs-root`; see `../review/README.md`).

## Pipeline

1. **Stereo.**
   - FFS (`23-36-37`, 8 iterations, max disparity 192) runs on the IR pair, tiled to 3 channels.
   - f·B is fitted per episode as median(disparity × D405 depth), using the camera's own factory calibration.
   - fx = f·B / 18.03 mm (the IR1 to IR2 baseline, measured on the robot unit).
   - cx and cy come from the robot-wrist D405. This is an approximation for the wand unit.
2. **Tool mask.** The scraper is static in the camera view. Pixels with near-constant, close disparity over the episode are masked out of the geometry.
3. **Pose.**
   - Starting pose: T_fixture_cam = T_fixture_tcp (tag trajectory) · T_tcp_d405 (`frame_conventions.py`).
   - **Global correction:** one rigid transform per episode, in the fixture frame. It is the mean of point-to-plane alignments of tag-visible frames to the mesh.
   - **Per-frame correction:** a damped point-to-plane step that removes the remaining pose noise. The damping keeps the unobservable slide along the stringer axis at zero.
4. **Distance.** Signed closest-point distance to the Fix B mesh (`fixb_field.npz`, scan `stringer_scan_20261008_170729`, apron excluded). Positive means the point lies on the field-normal side, which is above the bare mold.
5. **Heatmap.**
   - Points within 15 mm of the mold are binned on a top-down fixture X-Z grid with 2 mm cells: +X right, +Z (operator side) down.
   - `heat_live` is the newest value per cell, which is what a policy would see at that moment.
   - `heat_ffs` / `heat_native` are the mean over the episode.
   - Only frames whose alignment converged (at least 50% of on-mold points within 2 mm) feed the maps and the cloud. The videos show every frame.

## Caveats

- **Handheld pose is the limit, not stereo.** A tag is in view in only about 20% of frames. The raw tag pose puts the cloud 5 mm (tag visible) to 14 mm (T265-only) below the mesh. All absolute mm numbers here are after alignment to the mesh. That alignment absorbs uniform offsets such as ply thickness, so it only keeps *local* deviations like ridges, bridging and edges.
- **Constant mold/mesh offset.** Each episode needs about 3° and 5 to 11 mm relative to the tags. Either the mold moved relative to the tags since the 2026-10-08 scan, or the tag map or mesh registration is off. On the robot, pose would come from UR kinematics plus a hand-eye calibration, so this pose noise mostly disappears there. The fixture extrinsics still matter.
- **Gate bias.** The gate (`--min-frame-fit`) biases the episode maps toward agreeing with the mold. `frames_used_frac` in `stats.json` shows how much it dropped.
- **Wand intrinsics.** These are estimated, not read from the device. Read them from the wand's D405 (`pyrealsense2` on the Pi) to remove this error.

## Defect detection and policy inputs

- `defects_A/`: approach A. It aligns each frame robustly to the mold, then subtracts a per-location baseline. See `defects_A/README.md`, including the "Robot rollouts" section.
- `build_policy_dataset.py`: copies an `acp_replay_buffer.zarr` and writes the FFS depth and the approach-A defect into `depth_0`.
- Live inference uses the same encoding (see `PyriteEnvSuites/envs/task/ffsA_obs.py`).

Approaches B, C and D (and D2) were explored in November 2026 and dropped in favour of A. Their code was never committed and was deleted at the merge into `simple_umi_test`. Their results and outputs are described in `docs/log/2026-11-16-*` and `2026-11-17-*`.
