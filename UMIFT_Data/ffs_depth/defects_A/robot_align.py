#!/usr/bin/env python3
"""Approach A on robot rollouts, step 2: per-frame fit with the single calibration (calib.json),
with and without per-frame refinement.

For each frame: T_fixture_cam = F @ T_fixture_from_right_base @ T_base_tcp(t) @ X.
  kin     no correction at all: fit_kin, resid_kin / cell_kin
  ref     + per-frame Tukey refinement (ffs_episode-style gated step) and, if fit < 0.5, the
          multi-start fallback (identity + previous converged correction + perturbations):
          fit_ref, corr_t_mm / corr_r_deg (size of the correction), resid_ref / cell_ref
Writes A_robot/<episode>/align.zarr (+ ep_sum/ep_cnt for both, stats.json).

    ~/miniforge3/envs/ffs/bin/python robot_align.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import zarr

import core as C
import robot_common as RC


def process(name):
    t0 = time.time()
    cal = json.load(open(RC.OUT_R / "calib.json"))
    X = np.array(cal["global"]["X_tcp_cam"])
    F = np.array(cal["global"]["F_fixture"])
    dt = float(cal.get("dt_used", 0.0))
    Tfb = RC.T_fixture_from_right_base()
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    ep = RC.RobotEpisode(name).load_disp()
    out = RC.OUT_R / name
    out.mkdir(parents=True, exist_ok=True)
    T = ep.T
    rng = np.random.default_rng(0)
    z = zarr.open(str(out / "align.zarr"), "w")
    arr = {}
    for k in ("kin", "ref"):
        arr[f"resid_{k}"] = z.full(f"resid_{k}", shape=(T, C.H, C.W), chunks=(16, C.H, C.W), dtype="f2", fill_value=np.nan)
        arr[f"cell_{k}"] = z.full(f"cell_{k}", shape=(T, C.H, C.W), chunks=(16, C.H, C.W), dtype="i4", fill_value=-1)
    nc = sp.ns * sp.nu
    acc = {k: (np.zeros(nc), np.zeros(nc)) for k in ("kin", "ref")}
    rec = {k: np.full(T, np.nan) for k in ("fit_kin", "fit_ref", "corr_t_mm", "corr_r_deg", "med_kin_mm",
                                            "med_ref_mm", "absmed_kin_mm", "fallback", "n_pts")}
    T_kin = np.zeros((T, 4, 4))
    D_prev = np.eye(4)
    pert = C.perturbation_seeds()
    for i in range(T):
        Tk = F @ Tfb @ ep.T_base_tcp(ep.server_t[i] + dt) @ X
        T_kin[i] = Tk
        Pc, pix = ep.cloud_cam(ep.depth(i))
        rec["n_pts"][i] = len(Pc)
        if len(Pc) < 500:
            continue
        Pw = C.xf(Pc, Tk)
        # --- kinematics only
        sd, cp, _, apr = mold.closest(Pw)
        on = (np.abs(sd) < C.fe.ON_MOLD_MM / 1000) & ~apr
        rec["fit_kin"][i] = float(np.mean(np.abs(sd[on]) < C.FIT_TOL)) if on.any() else 0.0
        if on.sum() > 50:
            rec["med_kin_mm"][i] = float(np.median(sd[on]) * 1000)
            rec["absmed_kin_mm"][i] = float(np.median(np.abs(sd[on])) * 1000)

        def store(key, sd, cp, apr, ok_frame):
            r = np.full(C.H * C.W, np.nan, np.float32)
            cm = np.full(C.H * C.W, -1, np.int32)
            r[pix] = sd * 1000
            onm = (np.abs(sd) < C.fe.ON_MOLD_MM / 1000) & ~apr
            cc = np.where(onm, sp.cells(cp), -1)
            cm[pix] = cc
            arr[f"resid_{key}"][i] = r.reshape(C.H, C.W)
            arr[f"cell_{key}"][i] = cm.reshape(C.H, C.W)
            if ok_frame:
                m = (cc >= 0) & (np.abs(sd) < 0.010)
                np.add.at(acc[key][0], cc[m], sd[m] * 1000)
                np.add.at(acc[key][1], cc[m], 1)

        store("kin", sd, cp, apr, rec["fit_kin"][i] >= C.MIN_FIT)
        # --- per-frame refinement
        D = C.align_standard(Pw, mold, "tukey")
        f = mold.frac_close(Pw, D)
        rec["fallback"][i] = 0
        if f < C.MIN_FIT:
            c = Pw.mean(0)
            D2, _ = C.align_fallback(Pw, mold, [np.eye(4), D_prev] + [C._about(S, c) for S in pert], rng)
            f2 = mold.frac_close(Pw, D2)
            if f2 > f:
                D, f, rec["fallback"][i] = D2, f2, 1
        rec["fit_ref"][i] = f
        if f >= C.MIN_FIT:
            D_prev = D
        c = Pw.mean(0)
        rec["corr_t_mm"][i] = float(np.linalg.norm(C.xf(c[None], D)[0] - c) * 1000)
        rec["corr_r_deg"][i] = C.rot_deg(D)
        sd2, cp2, _, apr2 = mold.closest(C.xf(Pw, D))
        on2 = (np.abs(sd2) < C.fe.ON_MOLD_MM / 1000) & ~apr2
        if on2.sum() > 50:
            rec["med_ref_mm"][i] = float(np.median(sd2[on2]) * 1000)
        store("ref", sd2, cp2, apr2, f >= C.MIN_FIT)
        if i % 300 == 0:
            print(f"[robot-align] {RC.short_name(name)} {i}/{T} ({time.time() - t0:.0f}s)", flush=True)
    for k, v in rec.items():
        z.array(k, v)
    z.array("T_kin", T_kin)
    z.attrs.update(dict(name=name, grid_shape=list(sp.shape), dt=dt))
    for k, (s_, c_) in acc.items():
        np.save(out / f"ep_sum_{k}.npy", s_.reshape(sp.shape).astype(np.float32))
        np.save(out / f"ep_cnt_{k}.npy", c_.reshape(sp.shape).astype(np.int32))
    np.save(out / "tool_mask.npy", ep.tool_mask)
    valid = np.isfinite(rec["fit_kin"])

    def q(x, p):
        x = x[np.isfinite(x)]
        return float(np.percentile(x, p)) if x.size else None
    st = dict(name=name, frames=T, frames_with_cloud=int(valid.sum()),
              conv_kin=float(np.mean(rec["fit_kin"][valid] >= C.MIN_FIT)),
              conv_ref=float(np.mean(rec["fit_ref"][valid] >= C.MIN_FIT)),
              median_fit_kin=q(rec["fit_kin"], 50), median_fit_ref=q(rec["fit_ref"], 50),
              median_signed_kin_mm=q(rec["med_kin_mm"], 50), p5_p95_signed_kin_mm=[q(rec["med_kin_mm"], 5), q(rec["med_kin_mm"], 95)],
              median_abs_kin_mm=q(rec["absmed_kin_mm"], 50),
              corr_t_mm_median=q(rec["corr_t_mm"], 50), corr_t_mm_p95=q(rec["corr_t_mm"], 95),
              corr_r_deg_median=q(rec["corr_r_deg"], 50), corr_r_deg_p95=q(rec["corr_r_deg"], 95),
              fallback_frac=float(np.nanmean(rec["fallback"])), seconds=time.time() - t0)
    (out / "stats.json").write_text(json.dumps(st, indent=2))
    print("[robot-align] done", json.dumps(st), flush=True)
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--episodes", nargs="*", default=RC.EPISODES)
    a = p.parse_args()
    with Pool(a.workers) as pool:
        pool.map(process, a.episodes, chunksize=1)


if __name__ == "__main__":
    main()
