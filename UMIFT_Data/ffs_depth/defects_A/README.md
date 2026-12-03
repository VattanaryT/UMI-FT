# Defect detection, approach A: robust mold alignment + per-location baseline

Prototype for finding layup defects (bridges over the concave fillets, wrinkles/ridges) in the
wand's FFS stereo depth. The idea is to remove the systematic error that appears at the same
mold location in every episode by subtracting a baseline learned from the other episodes.

Builds on `../ffs_episode.py` (imported, not modified). Runs in the `ffs` env.
Outputs go to `/mnt/data/umidata/ft/ffs_depth_proto/defects/A/`.

## Pipeline

1. **Disparity** (`run_ffs_disp.py`). FFS only, cached as `disp_cache/<dataset>/ep<NNN>_<stem>/disp_ffs.npz`.
   The 5 episodes already processed by `ffs_episode.py` reuse their cache in `ffs_depth_proto/`.
2. **Robust alignment** (`align_episode.py`, `core.py`). Starts from the tag pose, as before.
   - **Global correction** per episode. Same as `ffs_episode.py`.
   - **Per-frame point-to-plane GN** with an **annealed Tukey biweight** (cut-off 20, 10, 6, 4, 3 mm).
     Same damping as before. A residual beyond the cut-off gets exactly zero weight.
   - **Multi-start fallback** for frames that fail (fit < 0.5). It tries these seeds:
     - identity,
     - the corrections of the nearest converged frames (±45 frames),
     - 8 perturbations (±8 mm in y/z, ±4° about x/y).

     Each seed gets a short Tukey refine on 2500 random points and is scored by the number of points within 2 mm. The winner gets a gated refine. Two rounds, so frames recovered in round 1 can seed their neighbours.
   - It also reruns the original Huber alignment so the convergence rates can be compared directly.
     My rerun reproduces `ffs_episode.py`'s `frames_used_frac` exactly.
   - Writes `align.zarr` with:
     - `resid`: signed distance in mm, (T, 240, 320),
     - `cell`: surface cell per pixel,
     - `T_final`,
     - fits for each method.
3. **Surface parameterisation** (`core.SurfaceParam`).
   - u = fixture x (the stringer axis).
   - s = arc length along the median hat profile y(z).
   - Cells are 2 mm. This keeps the walls and fillets at full resolution, which the top-down X-Z grid squashes.
   - Concave fillets are taken from the profile curvature: the two wall-base fillets at z ≈ 12 mm and 117 mm.
4. **Leave-one-out baselines** (`baseline.py`). Each is a median over the *other* episodes.
   - `B_mold(u,s)`: the mean residual per cell in each episode, then the median across episodes.
   - `B_cam(pixel)`: the per-pixel median of `resid - B_mold`. It catches errors fixed to the camera (wand intrinsics) rather than to the mold.

   `B_mold` is fitted once, then `B_cam`, then `B_mold` again.
   **defect = resid − B_mold[cell] − B_cam**. A local high-pass (NaN-aware Gaussian, σ = 12 px ≈ 9 mm) is also offered.
5. **Sensitivity** (`sensitivity.py`).
   - Synthetic lifts are injected into the depth. Each pixel moves along its ray so that its normal offset grows by the lift.
   - Defect shapes:
     - bump: FWHM 5–30 mm,
     - ridge/wrinkle: FWHM 5–20 mm, 60 mm long,
     - bridge: parabolic over a concave fillet, span 10–30 mm, 40 mm long.
   - Heights are 0.5, 1, 2 and 4 mm.
   - The **full** per-frame pipeline is rerun (alignment included).
   - Detection: the maximum of the σ = 3 px smoothed map inside the footprint, compared with a threshold. The threshold is set so the frame false-positive (FP) rate is 5%. A frame counts as a false positive when the maximum over the whole on-mold region of an unmodified frame exceeds the threshold.
6. **Outputs** (`render.py`, `figures.py`).
   - Per episode: `defect.mp4`, `defect_episode.png`, `meta.json`.
   - `figures/*.png` and `summary.json`.

## Run

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-standard_bc/UMIFT_Data/ffs_depth/defects_A
PY=~/miniforge3/envs/ffs/bin/python
$PY run_ffs_disp.py --dataset-dir /mnt/data/umidata/ft/datasets/stringer_v3.5_base --episodes 5 10   # new episodes only
$PY align_episode.py --workers 5 --skip-done stringer_v3.5_base:0 stringer_v3.5_dagger:9 ...          # ~0.3-0.8 s/frame/worker
$PY baseline.py                     # -> baseline.npz (needs >= 4 aligned episodes)
$PY sensitivity.py --frames-per-ep 12 --max-eps 10 --workers 6
$PY render.py                       # videos + episode PNGs
$PY figures.py --grid stringer_v3.5_dagger:9:622 ...   # figures + summary.json
```

Also: `timecourse.py` scores fillet-band defects against episode time (to check the user's hint that bridging happens near the start), and `pick_frames.py` picks the top-scoring frames for the grids.

## Results (2026-11-15)

Data: 20 episodes, 18.6k frames.
- base: 0, 5, 10, 15, 20, 25, 30, 35, 40, 45.
- dagger: 1, 3, 5, 9, 12.
- dagger_2: 0, 3.
- dagger_3: 1, 10, 13.

The 15 new episodes ran at frame stride 2 (`A_FRAME_STRIDE=2`) because the CPU was shared. Disk use: 3.6 GB under `defects/A/`.

| | Huber (original) | annealed Tukey | Tukey + multi-start |
|---|---|---|---|
| frames converged (fit ≥ 0.5) | 81.8% | 82.1% | **90.7%** (per episode 74–99%) |

- **Tukey on its own changes almost nothing.** Small local defects barely pull either loss. In the synthetic tests the apparent/true height is 0.75–0.81 for both Tukey and Huber; the shortfall comes from the 3 px smoothing used to measure it.
- **The fallback is what helps.** Seeding from neighbouring converged frames recovers about half of the failures. The recovered frames look like their neighbours.
- **The mold baseline is real and repeatable.**
  - Raw episode maps correlate between episodes (median r = 0.90).
  - Leave-one-out subtraction cuts the top-down RMS from 1.73 to 0.52 mm.
  - A same-session baseline gives 0.51 mm.
  - The camera-pixel term is small (0.25 mm RMS) and adds nothing.
  - The bands sit at the hat walls next to the fillets: about −3 mm, a mesh/registration error.
- **Per frame the floor is too high.**
  - The robust std per pixel is 1.11 mm after both baselines (0.50 mm with the high-pass), with heavy tails (95th percentile of clean pixels: 4.1 mm, or 2.0 mm high-passed).
  - Detection at 5% pixel FP: 4 mm defects 6–48%, 2 mm defects ≤ 11%.
  - Frame-level (max over the frame) is useless: the 95th percentile of the clean-frame maximum is 11–15 mm.
- **Episode top-down maps (semi-synthetic).**
  - The lift is added to real episode maps and compared against the cell distribution of clean maps (robust std 0.35 mm).
  - 2 mm defects: 90–100% detected at 5% cell FP; 15–85% at 1%.
  - 4 mm defects: ≥ 95% at 1%.
  - 1 mm defects: 30–60% at 5%.
- **Qualitative checks.**
  - Visible lifted, wavy ply edges show up as +2–3 mm streaks in exactly the right place (`figures/frames_visible_edge_waves.png`: dagger 9 f747, base 0 f526, dagger 3 f701).
  - The share of fillet pixels with defect > 1.5 mm peaks at the start of the episode and again at about t = 0.45, which is the start of the second-side pass (`figures/timecourse.png`). Overall it is 16% in the first quarter against 11% later, and 15 of 20 episodes are higher at the start.
  - Top-scoring early frames show ply draped over the hat but not yet formed into the fillet.
  - Confounds: the start-of-pass views are farther away and more oblique, and non-fillet pixels are also somewhat higher at the start (18% vs 14%).

**Limitations.**
- Defects are injected into the FFS *output* depth, so the test does not show whether FFS resolves a 5 mm-wide bump in the IR pair.
- A defect present at the same mold location in most episodes (for example, start-of-pass bridging always at the same fillet) partly ends up in a median baseline.
- "Clean" frames are real frames, so they include real lifted ply. False-positive rates are therefore upper bounds.
- The baseline is tied to the mold position, the mesh and the tag map.

## Robot rollouts (2026-11-17): camera pose from UR kinematics

The robot runner's `D405RawRecorder` saves the wrist D405 IR pair to `<control_log>/<episode>/d405_raw/`. The robot pose is in `<server_episode_folder>/robot_data_0.json`.

Five episodes, 11,069 frames:
- `no_dagger` 17-53-43 and 17-56-28;
- `dagger_123` 17-59-54, 18-04-59 and 18-10-10.

Outputs are in `/mnt/data/umidata/ft/ffs_depth_proto/defects/A_robot/` (4.2 GB).

```bash
PY=~/miniforge3/envs/ffs/bin/python
$PY robot_ffs.py                      # FFS disparity, all frames (GPU, ~31 ms/frame) -> disp_cache/
$PY robot_calib.py --every 25 --dt -0.02   # one hand-eye X + one fixture correction F -> calib.json
$PY robot_align.py --workers 5        # per frame: kinematic pose only ("kin") and + per-frame refine ("ref")
$PY robot_report.py --pose kin        # baselines, noise, bridging metric, sensitivity, videos, metrics.json
$PY robot_metal_vs_ply.py             # residual split into bare aluminium vs carbon ply (IR brightness)
$PY robot_frames.py 17-59-54:150 ...  # RGB | IR | depth | residual | defect grid
```

### Pose model and timing

`p_fixture = F · T_fixture_from_right_base · T_base_tcp(t) · X · p_cam`, where:
- `T_fixture_from_right_base` comes from the workcell yaml;
- `ts_pose_fb` is `[x,y,z,qw,qx,qy,qz]`. The quaternion order is confirmed: the TCP z-axis comes out pointing down at the mold;
- `t` is the D405 `rs_timestamp_ms`, mapped host → server with a linear fit to `clock_sync` (residual < 0.01 ms). An extra −20 ms gives the best fit (see the timing scan below).

### Calibration (`calib.json`)

`robot_calib.py` fits one hand-eye X and one fixture correction F jointly over 444 frames from all 5 episodes (annealed Tukey, point-to-plane):
- **Starting point.** The wand mount as is gives fit 0.08 and 0% of frames converged. The camera pose is about 8 mm too low.
- **X relative to the wand mount:** (−16.2, +12.6, +13.6) mm, 1.35°.
- **F:** (−10.8, −5.2, +7.5) mm, 0.31°.
- **Result with no per-frame correction:** median fit 0.70; 90% of the calibration frames converged; median |distance| 0.84 mm.
- **Per-episode refits agree with the global one:**
  - X within 1–2 mm and 0.14–0.71°.
  - F within 2.6 mm, except a 9–11 mm slide along the stringer axis, which the extruded mold cannot constrain.
  - Each episode's own fit improves on the global one by at most 0.02.
- **Timing scan.** Shifting the capture time by −10 to −40 ms gives the best fit (0.705–0.708 vs 0.690 at 0). +20 ms gives 0.64 and +80 ms gives 0.42, so timing matters during motion.
- A coarse rotation grid search about the TCP origin fell into a wrong basin. Refining each guess first (wand mount, and the wand mount rotated 180° about TCP z) and keeping the best works.

### Pose stability (`metrics.json["pose_stability"]`)

All 11,069 frames, compared with the handheld equivalent: tag pose plus the per-episode global correction, before any per-frame step.

| | robot, kinematics + 1 calibration | + per-frame refine | handheld, tag + global (no per-frame) | handheld after refine + fallback |
|---|---|---|---|---|
| frames converged (fit ≥ 0.5) | **92.1%** | 97.8% | 2.2% | 90.7% |
| median fit | 0.71 | 0.72 | 0.11 | 0.69 |
| per-frame median signed distance, 5–95% | −0.53 … +2.8 mm | −0.10 … +1.06 mm | −11.5 … +11.8 mm | |
| correction the refine still applies: normal shift, median / 95th percentile | 0.23 / 1.44 mm | | 5.4 / 11.9 mm | |
| correction at cloud centroid, median | 7.1 mm, 0.71° | | 18.5 mm, 2.26° | |

On the robot, the 7.1 mm centroid correction is mostly a slide along the stringer axis, which does not change the residual.

### Bare aluminium vs carbon ply (`robot_metal_vs_ply.py`)

Pixels are split by IR brightness (> 110 = bare aluminium, < 45 = carbon ply). On bare aluminium, the residual after the baseline is pure error:

| | robust std | within-frame robust std | 5–95% |
|---|---|---|---|
| robot | **0.60 mm** | 0.39 mm | −1.35 … +1.71 mm |
| handheld | 0.92 mm | 0.82 mm | −2.7 … +3.6 mm |

Carbon-ply pixels on the robot have a long positive tail (95th percentile +6.5 mm): this is real lifted or unpressed ply.

### Defect pipeline

- **The handheld baseline transfers only partly.**
  - The robot raw maps show the same −3 mm bands at the walls next to the fillets.
  - Correlation with the handheld baseline is 0.15–0.79. Subtracting it lowers the RMS in 2 of 5 episodes (1.76→1.09 and 1.85→1.36 mm) and raises it in the other three.
  - The robot leave-one-out baseline (4 other episodes) lowers the RMS in 4 of 5 (to 1.08–2.16 mm). Both are far above the handheld 0.52 mm, because the robot episode maps contain large real ply features (loose or bridged ply, +3 mm or more) that differ between episodes.
- **Per-frame pixel noise** (all on-mold pixels, ply included), robust std:
  - robot: 0.85 mm with the leave-one-out baseline and camera term, 0.40 mm high-passed;
  - handheld: 1.11 / 0.50 mm.
- **Bridging metric.** The share of fillet pixels with defect > 1.5 mm is 0.29 in the first 20% of an episode vs 0.054 later; 4 of 5 episodes are higher at the start. The per-frame median distance is +2 to +5 mm at episode starts and in a long stretch of each `no_dagger` run. RGB shows ply draped but not pressed there.
- **Per-frame injected-defect test** (`sensitivity_per_frame`).
  - The pose is fixed, so a lift adds one-for-one to the residual. It is injected in residual space.
  - The thresholds come from the robot's own "clean" pixels, which contain many real lifted-ply pixels (95th percentile 4.5 mm, or 2.3 mm high-passed). Detection at 5% pixel FP therefore stays low: 4 mm defects 5–33%.
  - This metric is limited by real defects in the background, not by pose noise. The bare-metal floor (95th percentile about 1.7 mm) is the better guide to what is detectable.

## Live inference (ffsA checkpoints)

Checkpoints trained on an `*_ffsA` dataset get the same `depth_0` live. Turn it on in `umift_env_runner.py`:
- `control_para["ffsA_depth"] = True`;
- `control_para["ffsA_baseline_npz"]` = the `baseline_all.npz` of the checkpoint's training dataset.

Pieces:
- `live.py` (`LiveA`): one frame from FFS disparity and a starting camera pose. It calls the training code: `core.align_standard` and `core.align_fallback`, the same float16 rounding, and `build_policy_dataset.encode`.
- `../live_server.py`: child process in the `ffs` env. It runs FFS and `LiveA`, talking over stdin/stdout.
- `PyriteEnvSuites/envs/task/ffsA_obs.py` (`FfsADepthSource`), runner side:
  - takes every `3 x slow_down_factor`-th IR pair, which is every 3rd frame in demo time, as in training;
  - starting pose: `F_fixture · T_fixture_from_right_base · T_base_tcp(capture − 20 ms) · X_tcp_cam`, from `PyriteConfig/tasks/umift/ffsA_robot_d405.npz`;
  - serves the policy window with the training zero-order hold.
- `PyriteConfig/tasks/umift/ffsA_robot_d405.npz`:
  - X and F from `robot_calib.py`, and the −20 ms capture offset;
  - the scraper tool mask: the union of the 5 recorded rollouts' masks;
  - the D405 serial it was fitted for.

  Refit it if the camera mount, the tool, the camera or the mold position changes.

Checks:
- `check_live_equivalence.py` (ffs env): with the training disparity and starting pose, live reproduces the training `depth_0` frames **bit for bit** (stringer_v4 episodes 1, 10 and 20: 88 of 88 frames). Frames where the training fallback ran are not compared.
- `replay_robot_live.py` (pyrite env): replays a recorded rollout in real time through the real worker. Results for 90 s of the 17-56-28 rollout:
  - 225 of 225 jobs done, none dropped;
  - 90% pass the gate;
  - latency 119 ms median (FFS 36 ms, alignment 78 ms);
  - the gate agrees with the offline `robot_align.py` on 98.7% of frames;
  - defect |live − offline| is 0.016 mm median and 0.4 mm p95. The cause is FFS batch 1 (live) vs batch 4 (offline).
