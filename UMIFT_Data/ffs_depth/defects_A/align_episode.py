#!/usr/bin/env python3
"""Approach A, stage 1: robust per-frame mold alignment + residual maps for one or more episodes.

For each frame (FFS depth, tool masked) it runs, from the same tag pose:
  huber   the original ffs_episode.py alignment (global + per-frame Huber, 2 mm) -> fit_huber
  tukey   same structure with the annealed Tukey refinement                    -> fit_tukey
  final   tukey, plus a multi-start fallback for frames with fit < 0.5: seeds from the nearest
          converged frames' corrections (pose error is temporally smooth) + 8 perturbations
          (+-8 mm y/z, +-4 deg about x/y); 2 rounds so recovered frames seed their neighbours.
fit = share of on-mold points (|sd| < 15 mm, not apron) within 2 mm (the --min-frame-fit rule).

Writes <out>/<dataset>/ep<NNN>_<stem>/align.zarr:
  resid (T,240,320) f16 mm   signed distance to the mold under the final pose (NaN invalid/tool)
  cell  (T,240,320) i4       surface (u,s) cell of each on-mold pixel (-1 otherwise)
  T_final (T,4,4), fit_huber, fit_tukey, fit_final, fallback (0 none, 1 used), ntags
and ep_sum.npy / ep_cnt.npy (per-cell sum/count of residual over converged frames, |r|<10 mm).

    ~/miniforge3/envs/ffs/bin/python align_episode.py stringer_v3.5_dagger:1 stringer_v3.5_base:0 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zarr

import core as C


HUBER_STRIDE = int(os.environ.get("A_HUBER_STRIDE", "1"))
# Process every FRAME_STRIDE-th frame only (extra baseline episodes on a busy machine); the
# others keep resid NaN / cell -1 / fits NaN and render.py holds the last processed frame.
FRAME_STRIDE = int(os.environ.get("A_FRAME_STRIDE", "1"))
CORES_PER_WORKER = int(os.environ.get("A_CORES_PER_WORKER", "0"))


def ep_out(key):
    return C.OUT_A / key


def process(spec: str):
    ds, idx = spec.split(":")
    if os.environ.get("A_WAIT_DISP"):  # disparity may still be being computed by run_ffs_disp.py
        import glob as g
        stem = Path(sorted(g.glob(str(C.DATASETS / ds / "zarr" / "*_unified.zarr")))[int(idx)]).name.replace("_unified.zarr", "")
        t_w = time.time()
        while time.time() - t_w < 7200:
            try:
                C.disp_cache_path(ds, int(idx), stem)
                break
            except FileNotFoundError:
                time.sleep(20)
    t0 = time.time()
    ep = C.EpisodeData(ds, int(idx))
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    out = ep_out(ep.key)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(idx))
    T = ep.T
    G_h, ng_h = C.global_correction(ep, mold, "huber")
    G_r, ng_r = C.global_correction(ep, mold, "tukey")
    print(f"[A] {ep.key}: T={T} global corr frames huber {ng_h} tukey {ng_r} "
          f"t_r {np.round(G_r[:3, 3] * 1000, 1)} mm rot {C.rot_deg(G_r):.2f} deg", flush=True)

    fit_h = np.full(T, np.nan)
    fit_t = np.full(T, np.nan)
    D_t = np.tile(np.eye(4), (T, 1, 1))
    clouds = {}
    proc = (np.arange(T) % FRAME_STRIDE) == 0
    for i in np.flatnonzero(proc):
        Pc, _ = ep.cloud_cam(ep.depth(i))
        if len(Pc) < 500:
            fit_h[i] = fit_t[i] = 0.0
            continue
        Tp = ep.tag_pose(i)
        if (i // FRAME_STRIDE) % HUBER_STRIDE == 0:  # original method, for the before/after convergence numbers only
            Pw = C.xf(Pc, G_h @ Tp)
            fit_h[i] = mold.frac_close(Pw, C.align_standard(Pw, mold, "huber"))
        Pw = C.xf(Pc, G_r @ Tp)
        D_t[i] = C.align_standard(Pw, mold, "tukey")
        fit_t[i] = mold.frac_close(Pw, D_t[i])
        if i % 200 == 0:
            print(f"[A] {ep.key} pass1 {i}/{T} ({time.time() - t0:.0f}s)", flush=True)

    # fallback, 2 rounds
    D_f = D_t.copy()
    fit_f = fit_t.copy()
    fb = np.zeros(T, np.int8)
    pert = C.perturbation_seeds()
    for rnd in range(2):
        conv = np.flatnonzero(fit_f >= C.MIN_FIT)
        fail = np.flatnonzero(fit_f < C.MIN_FIT)
        for i in fail:
            Pc, _ = ep.cloud_cam(ep.depth(i))
            if len(Pc) < 500:
                continue
            Pw = C.xf(Pc, G_r @ ep.tag_pose(i))
            c = Pw.mean(0)
            seeds = [np.eye(4), D_f[i]]
            if len(conv):
                k = np.searchsorted(conv, i)
                for j in (k - 1, k):
                    if 0 <= j < len(conv) and abs(conv[j] - i) <= 45:
                        seeds.append(D_f[conv[j]])
            seeds += [C._about(S, c) for S in pert] if rnd == 0 else []
            D, _ = C.align_fallback(Pw, mold, seeds, rng)
            f = mold.frac_close(Pw, D)
            if f > fit_f[i]:
                D_f[i], fit_f[i], fb[i] = D, f, 1
        print(f"[A] {ep.key} fallback round {rnd}: {len(fail)} failing -> "
              f"{int((fit_f < C.MIN_FIT).sum())} ({time.time() - t0:.0f}s)", flush=True)

    # final residual maps
    z = zarr.open(str(out / "align.zarr"), "w")
    a_r = z.full("resid", shape=(T, C.H, C.W), chunks=(16, C.H, C.W), dtype="f2", fill_value=np.nan)
    a_c = z.full("cell", shape=(T, C.H, C.W), chunks=(16, C.H, C.W), dtype="i4", fill_value=-1)
    T_final = np.zeros((T, 4, 4))
    nc = sp.ns * sp.nu
    s_sum, s_cnt = np.zeros(nc), np.zeros(nc)
    for i in np.flatnonzero(proc):
        Tf = D_f[i] @ G_r @ ep.tag_pose(i)
        T_final[i] = Tf
        Pc, pix = ep.cloud_cam(ep.depth(i))
        r = np.full(C.H * C.W, np.nan, np.float32)
        cm = np.full(C.H * C.W, -1, np.int32)
        if len(Pc):
            sd, cp, _, apr = mold.closest(C.xf(Pc, Tf))
            r[pix] = sd * 1000
            on = (np.abs(sd) < C.fe.ON_MOLD_MM / 1000) & ~apr
            cc = np.where(on, sp.cells(cp), -1)
            cm[pix] = cc
            if fit_f[i] >= C.MIN_FIT:
                m = (cc >= 0) & (np.abs(sd) < 0.010)
                np.add.at(s_sum, cc[m], sd[m] * 1000)
                np.add.at(s_cnt, cc[m], 1)
        a_r[i] = r.reshape(C.H, C.W)
        a_c[i] = cm.reshape(C.H, C.W)
    z.array("T_final", T_final)
    for k, v in dict(fit_huber=fit_h, fit_tukey=fit_t, fit_final=fit_f, fallback=fb, processed=proc,
                     ntags=np.array([ep.ntag(i) for i in range(T)])).items():
        z.array(k, np.asarray(v))
    z.attrs.update(dict(key=ep.key, stem=ep.stem, pad=ep.pad, fB=ep.fB, fx=ep.fx, G_tukey=G_r.tolist(),
                        G_huber=G_h.tolist(), grid_shape=list(sp.shape), cell_m=C.CELL, frame_stride=FRAME_STRIDE))
    np.save(out / "ep_sum.npy", s_sum.reshape(sp.shape).astype(np.float32))
    np.save(out / "ep_cnt.npy", s_cnt.reshape(sp.shape).astype(np.int32))
    hs = np.isfinite(fit_h)  # Huber may be run on a frame subset (A_HUBER_STRIDE); compare on it
    st = dict(key=ep.key, frames=T, huber_stride=HUBER_STRIDE, conv_huber=float(np.mean(fit_h[hs] >= C.MIN_FIT)),
              conv_tukey_on_huber_frames=float(np.mean(fit_t[hs] >= C.MIN_FIT)),
              conv_final_on_huber_frames=float(np.mean(fit_f[hs] >= C.MIN_FIT)),
              conv_tukey=float(np.mean(fit_t[proc] >= C.MIN_FIT)), conv_final=float(np.mean(fit_f[proc] >= C.MIN_FIT)),
              frame_stride=FRAME_STRIDE, frames_processed=int(proc.sum()),
              median_fit_huber=float(np.nanmedian(fit_h)), median_fit_tukey=float(np.nanmedian(fit_t)),
              median_fit_final=float(np.nanmedian(fit_f)), fallback_frac=float(fb[proc].mean()),
              global_frames_huber=ng_h, global_frames_tukey=ng_r, seconds=time.time() - t0)
    (out / "align_stats.json").write_text(json.dumps(st, indent=2))
    print("[A] done", json.dumps(st), flush=True)
    return st


def _pin():
    """Pin each worker to its own few cores so open3d/TBB does not spawn 32 threads per worker."""
    if CORES_PER_WORKER > 0:
        import multiprocessing as mp
        k = (mp.current_process()._identity or (1,))[0] - 1
        n = os.cpu_count()
        os.sched_setaffinity(0, {(k * CORES_PER_WORKER + j) % n for j in range(CORES_PER_WORKER)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("specs", nargs="+", help="dataset:acp_index")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-done", action="store_true")
    a = p.parse_args()
    specs = a.specs
    if a.skip_done:
        import glob as g
        specs = [s for s in specs if not g.glob(str(C.OUT_A / s.split(':')[0] / f"ep{int(s.split(':')[1]):03d}_*" / "align_stats.json"))]
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if a.workers <= 1:
        for s in specs:
            process(s)
    else:
        with Pool(a.workers, initializer=_pin) as pool:
            pool.map(process, specs, chunksize=1)


if __name__ == "__main__":
    main()
