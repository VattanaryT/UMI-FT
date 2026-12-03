#!/usr/bin/env python3
"""Export approach-A per-frame defect maps as policy inputs (one npz per episode).

Input: align.zarr of every episode of one dataset under $A_OUT_ROOT (align_episode.py, here
run with A_FRAME_STRIDE=3). Baseline: per-location mold baseline B_mold on the (u, s) surface grid,
leave-one-out over the episodes of this dataset only (each episode's map excludes itself), plus
the all-episode baseline for inference. No camera-pixel term (B_cam): it was ~0.25 mm RMS, gave
no improvement, and is tied to the wand's camera unit.

Writes <out>/<dataset>/ep<NNN>_<stem>.npz with
  frame        int32 (N,)  unified camera frame indices (0-based, no start pad)
  defect_mm    f16 (N,240,320)  resid - B_mold_loo[cell]; NaN off-mold / tool / no depth / no baseline
  frame_ok     bool (N,)   alignment gate (>= 50% of on-mold points within 2 mm)
  fit          f32 (N,)    the gate's fit fraction
  ffs_depth_m  f16 (N,240,320)  FFS depth (m) along the IR1 optical axis, NaN invalid (tool NOT masked)
  tool_mask    bool (240,320)
and <out>/<dataset>/baseline_all.npz, baseline_loo.npz.

    A_OUT_ROOT=/mnt/data/umidata/ft/ffs_depth_proto/defects/A_base47 \
      ~/miniforge3/envs/ffs/bin/python policy_inputs.py --dataset stringer_v3.5_base --workers 8
"""
from __future__ import annotations

import argparse
import glob
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zarr

import baseline as BL
import core as C

OUT = C.PROTO / "policy_inputs"


def ep_dirs(ds):
    unified = sorted(glob.glob(str(C.DATASETS / ds / "zarr" / "*_unified.zarr")))
    out = []
    for i, u in enumerate(unified):
        stem = Path(u).name.replace("_unified.zarr", "")
        out.append((i, stem, C.OUT_A / ds / f"ep{i:03d}_{stem}"))
    return out


def write_episode(job):
    ds, i, stem, d, B, shape = job
    ep = C.EpisodeData(ds, i)
    path = OUT / ds / f"ep{i:03d}_{stem}.npz"
    ok_align = (d / "align_stats.json").is_file()
    if ok_align:
        z = zarr.open(str(d / "align.zarr"), "r")
        proc = np.asarray(z["processed"][:]).astype(bool) if "processed" in z else np.ones(ep.T, bool)
        frames = np.flatnonzero(proc)
        fit = np.asarray(z["fit_final"][:])[frames].astype(np.float32)
    else:  # alignment failed / missing: still write the file, all frames flagged
        frames = np.arange(0, ep.T, 3)
        fit = np.zeros(len(frames), np.float32)
    N = len(frames)
    defect = np.full((N, C.H, C.W), np.nan, np.float16)
    depth = np.full((N, C.H, C.W), np.nan, np.float16)
    Bf = B.ravel()
    for k, f in enumerate(frames):
        depth[k] = ep.depth(f, tool=False)
        if ok_align:
            r = np.asarray(z["resid"][f], np.float32)
            cl = np.asarray(z["cell"][f])
            b = np.where(cl >= 0, Bf[np.maximum(cl, 0)], np.nan)
            defect[k] = (r - b).astype(np.float16)  # NaN where cell < 0 or no baseline
    frame_ok = np.nan_to_num(fit, nan=0.0) >= C.MIN_FIT
    np.savez_compressed(path, frame=frames.astype(np.int32), defect_mm=defect, frame_ok=frame_ok, fit=fit,
                        ffs_depth_m=depth, tool_mask=ep.tool_mask)
    return dict(episode=i, stem=stem, file=str(path), frames=int(N), frame_ok_frac=float(frame_ok.mean()) if N else 0.0,
                aligned=ok_align, pad=int(ep.pad), unified_frames=int(ep.T))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="stringer_v3.5_base")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    ds = a.dataset
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    eps = ep_dirs(ds)
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    shape = sp.shape
    M, have = [], []
    for i, stem, d in eps:
        if (d / "align_stats.json").is_file():
            M.append(BL.accumulate(zarr.open(str(d / "align.zarr"), "r"), shape, stride=1)[0])
            have.append(i)
        else:
            M.append(np.full(shape, np.nan, np.float32))
    M = np.stack(M)
    E = len(eps)
    B_loo = np.stack([BL.loo_median(M, e) for e in range(E)])
    n = np.isfinite(M).sum(0)
    with np.errstate(all="ignore"):
        B_all = np.where(n >= BL.MIN_EPS, np.nanmedian(M, 0), np.nan).astype(np.float32)
    common = dict(grid_shape=np.array(shape), cell_m=C.CELL, u0_m=sp.u0, profile_z_m=sp.zb, profile_s_m=sp.sb,
                  mold_field=C.fe.DEFAULT_MOLD, on_mold_mm=C.fe.ON_MOLD_MM)
    np.savez_compressed(OUT / ds / "baseline_all.npz", B_mold_mm=B_all, n_episodes_per_cell=n.astype(np.int16),
                        episodes=np.array([f"ep{i:03d}_{s}" for i, s, _ in eps]), **common)
    np.savez_compressed(OUT / ds / "baseline_loo.npz", B_mold_loo_mm=B_loo, episode_maps_mm=M,
                        episodes=np.array([f"ep{i:03d}_{s}" for i, s, _ in eps]), **common)
    jobs = [(ds, i, s, d, B_loo[i], shape) for i, s, d in eps]
    with Pool(a.workers) as pool:
        res = pool.map(write_episode, jobs, chunksize=1)
    (OUT / ds / "episodes.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["episode"], r["frames"], f"{r['frame_ok_frac']:.3f}", "aligned" if r["aligned"] else "NOT ALIGNED", flush=True)
    print("total frames", sum(r["frames"] for r in res), "ok", sum(r["frames"] * r["frame_ok_frac"] for r in res))


if __name__ == "__main__":
    main()
