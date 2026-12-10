---
date: 2026-12-10
stream: frame
branch: surface_frame
commit: uncommitted
status: in-progress
artifacts: []
---
# Hardware rollout evaluation

Plan only. No protocol yaml, no results table, and no viewer until this is reviewed. This file sits next to `surface/eval/openloop_protocol.yaml`.

Every recorded rollout lands in one table so checkpoints, molds, human demos, and external baselines can be compared later. The chart shape matches `PyriteEnvSuites/scripts/plot_layup_eval_compare.py`: zone bars, one dot per rollout, a human reference line, and the median rollout's scan heatmap. The page is new. Its layout, once locked, follows the same rule as `surface/viewers/layout_spec.yaml`.

## Decisions

- 5 rollouts per checkpoint per mold, all from one taught start pose.
- The mold pose is the per-mold extrinsics yaml. Hover calibration is a visual sanity check. It feeds no number into rollouts or metrics.
- Force target is the demo normal-force distribution on that mold.
- Alignment flag is 1 mm RMS. That alignment is the post-rollout scan against the base scan, not the mold pose.
- An intervention is any stop, jog, or re-grasp.
- `record_results` defaults to false. Eval launch files set it true. Debug launches do not log a row.
- Thin stringer stays out until a placement is given. Bell stringer is the training mold (v4/v5). Subtle stringer is held-out, except a subtle fine-tune, which is in-train on subtle.

## Static and dynamic

Static files change only when a protocol version bump is approved:

- `surface/eval/rollout_protocol.yaml`
- extrinsics yamls
- base scans
- fields
- start-pose yamls
- the results-table schema and columns
- plot and viewer layout

Dynamic outputs:

- appended rows in `surface/eval/results/rollout.csv`
- per-rollout logs, scans, and videos
- plots regenerated from the csv

Code that records or plots never modifies a static file. A new metric or a new column is a new protocol version, not an edit of the current one.

## Protocol

`surface/eval/rollout_protocol.yaml`, versioned like `surface/eval/openloop_protocol.yaml`. The document hash is stored on every row.

A version lists:

- Molds, and whether each is held-out or in-train for each run name. The open-loop role rule stays: subtle is held-out except run name `r1rel_local_v2_subtle`.
- One taught start pose per mold, the `pose7` in `surface/configs/start_poses/`. The runner does not jog to it. The operator teaches it, and the row records the pose that was filled.
- The extrinsics yaml, field, and base scan for each mold.
- Rollouts per condition: 5.
- Scan procedure: post-rollout laser scan, the mold's base scan, and the alignment mask.
- Metric definitions below.

## What a rollout reads

- The mold's extrinsics yaml. That is the mold pose.
- The field npz.
- The base scan.
- Control log: TCP pose, wrench, timestamps.
- Post-rollout laser scan.
- Wrist and Orbbec video paths.

Each results row records the extrinsics, field, and base-scan files used, as path plus sha256.

`record_results: false` still writes the control log and video. It does not append a row.

## Scan alignment

Before any distance, align the post-rollout scan to the base scan with point-to-plane ICP (Open3D, same kind of fit as `surface/one_off/heldout_blue_register.py`). Fit only on regions the ply does not touch: mold edges and the fixture. Store alignment RMS on the row. RMS above 1 mm flags the row. The row is kept either way, so the cutoff can change without rescanning. This fit is not written back into the extrinsics yaml or the field.

Zone distance then uses the existing left / center / right split along z from `plot_layup_eval_compare.py`, after that alignment. `compare_pointcloud_distance` supplies the distances.

## Metrics

Contact is `||F|| > 8 N`, the same threshold as open-loop.

- Scan distance: median, and median in left, center, and right.
- Coverage: fraction of base-scan points in the layup zone (everything outside the alignment mask) that have a neighbor in the aligned post-scan within one scan voxel. A missed end of the stringer drops this.
- Force: on contact steps, F·n p50 and p95. The target is the same two quantiles on demo contact steps for that mold. The error is rollout p50 minus demo p50. Bell demos are the v5 contact steps. Subtle demos are the six `blue_stringer_evals` episodes. Thin has no demo distribution until a placement and demos exist.
- Percent of time in contact, and duration.
- Interventions: count of stops, jogs, and re-grasps. A count above zero stays in the table and is marked. It is not dropped.

## Table

`surface/eval/results/rollout.csv`, append-only, one row per rollout. Same loader style as `surface/eval/protocol.py`.

Columns: ckpt, run name, mold, held-out or in-train, start pose, protocol version, extrinsics path and sha256, field path and sha256, base-scan path and sha256, the metrics above, alignment RMS, video paths, notes. Human demos and external baselines are rows with an empty ckpt and a source column (`human`, `teammate`, or a name).

The viewer reads only this csv. Regenerating a plot does not edit the protocol, the extrinsics, the field, the base scan, or the start pose.

## Reuse

- `surface/eval/protocol.py` for load, hash, and append.
- The dataset registry for checkpoint, field, and normalizer identity.
- `compare_pointcloud_distance` for zone distance.
- Open3D ICP, as in `heldout_blue_register.py`, for alignment.

No new mesh or ICP code until those do not fit.

## Not in this plan yet

- The protocol yaml, the csv writer, the `record_results` key, and the viewer. Those wait for review.
- Thin stringer rows. They wait for a placement.
- Which scan is the human-optimal reference for the bell stringer, and whether subtle has one. Left open.
