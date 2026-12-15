# Hardware session 2026-12-15

Same command for a dry-run and for the robot. `--dry-run` is the only extra flag. `--realtime` slows a dry-run so the viewer can show horizons as they are written. It does nothing on a robot launch.

Worktree: `/home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames`

## From the laptop

```bash
ssh -L 8094:127.0.0.1:8094 geodude-control
```

Open http://127.0.0.1:8094 after the viewer is up.

## On geodude-control

```bash
cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames
source /home/boeing/umi_ft_ws/worktrees/activate.sh UMI-FT-surface_frames
tmux new -s viewer
```

In that tmux window, one viewer per mold. Bell runs use `bell`. Subtle runs use `subtle`. Point `--live` at the run directory. It waits until `ep_000` has a zarr, then follows the newest episode.

```bash
/usr/bin/python3 surface/viewers/rollout_check.py --preset bell \
  --live /mnt/data/umidata/ft/vtevy/rollouts/2026-12-15/v2_noaug_bell
```

Detach with Ctrl-b d. A second window is `tmux new -s launch`.

## Launch

Robot, in the launch tmux:

```bash
/home/boeing/miniforge3/envs/pyrite/bin/python \
  surface/backends/hardware/flat_launch.py \
  surface/configs/launch_flat/v2_noaug_bell.yaml
```

Dry-run, same command plus one flag. Add `--realtime` when the viewer should update during the replay.

```bash
/home/boeing/miniforge3/envs/pyrite/bin/python \
  surface/backends/hardware/flat_launch.py \
  surface/configs/launch_flat/v2_noaug_bell.yaml --dry-run --realtime
```

Do not edit a launch yaml during the session. Copy it to a new name and change the copy.

The four yamls, in the order to run them:

1. `surface/configs/launch_flat/v2_noaug_bell.yaml` with `--preset bell`
2. `surface/configs/launch_flat/v5_noaug_bell.yaml` with `--preset bell`
3. `surface/configs/launch_flat/v2_aug_bell.yaml` with `--preset bell`
4. `surface/configs/launch_flat/v2_subtle_zeroshot.yaml` with `--preset subtle`
5. `surface/configs/launch_flat/v2_subtle_ft.yaml` with `--preset subtle`

`v5_noaug_bell.yaml` uses `r1rel_local_v2_v5/latest.ckpt` and the v5 normalizer whose sha matches that file. The start pose is v5 episode 33, the training episode closest to the median start.

Thin is a separate file, `surface/configs/launch_flat/v2_noaug_thin.yaml`, with `--preset thin`. It is the v2 noaug checkpoint on `thin_stringer_cad`. Jog to the start, then record it. The runner does not jog to that pose. The command reads the wrist and refuses if the file already exists.

```bash
/home/boeing/miniforge3/envs/pyrite/bin/python surface/tools/record_start_pose.py --out surface/configs/start_poses/thin_episode0.yaml
```

## At the y/n prompt

The printer shows the run name, the checkpoint path, sha256 and mtime, the start episode, and the mold with its field path. Check those four before typing `y`:

- `base_pose` is `measured`
- the checkpoint sha matches the file you meant to run
- the mold field is the v4 field for a bell run, or the blue field for a subtle run
- the log directory is today's date and this run name, and it does not already exist

`n` exits without moving the robot. A dry-run does not ask y/n.

## Stop

- `n` at the prompt, before the episode starts
- in the runner menu, `q`
- Ctrl-C in the launch tmux

A clamp-normal refusal holds. That horizon is not sent, and the arm keeps the last command. The episode ends on the third refusal in a row. The process stays up.

## Where episodes land

Robot:

`/mnt/data/umidata/ft/vtevy/rollouts/2026-12-15/<run>/ep_000`

Dry-run:

`/mnt/data/umidata/ft/vtevy/rollouts/dry/2026-12-15/<run>/ep_000`

The next episode in the same launch is `ep_001`. A folder with no zarr is not a finished episode.

## Results

```bash
/usr/bin/python3 surface/viewers/results_view.py
```

Hardware rows: `/mnt/data/umidata/ft/vtevy/rollouts/results.csv`

Dry-run rows: `/mnt/data/umidata/ft/vtevy/rollouts/results_dry.csv`

Coverage is blank until a post-rollout scan is stored. The other columns are filled from the episode zarr.
