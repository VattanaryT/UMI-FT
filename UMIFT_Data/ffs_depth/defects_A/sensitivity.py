#!/usr/bin/env python3
"""Approach A, stage 3: synthetic-defect sensitivity test.

For sampled converged frames, lift the surface in the FFS depth image (each pixel moves along
its viewing ray so that its normal offset from the mold grows by the lift, i.e. the true
geometry of a raised ply) and rerun the full per-frame pipeline from the tag pose:
Tukey alignment (+ fallback seeded with identity and the clean frame's correction, as a
converged neighbour would), residual, LOO baselines. Huber alignment is run too, for contrast.

Defects (lift in mold surface coords u = x, s = profile arc length):
  bump    Gaussian, FWHM w
  ridge   wrinkle: Gaussian across (FWHM w), 60 mm long, along u or along s (random)
  bridge  ply lifted over a concave fillet: parabolic across the fillet (span w), 40 mm along u

Scores: smoothed (sigma 3 px) map; signal = max inside the footprint (lift >= h/2); clean
frame noise = max over the whole on-mold frame. Writes sens_results.npz / .json.

    ~/miniforge3/envs/ffs/bin/python sensitivity.py --frames-per-ep 15 --workers 6
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import zarr

import baseline as BL
import core as C

HEIGHTS = (0.5, 1.0, 2.0, 4.0)
SPECS = [("bump", w) for w in (5, 10, 20, 30)] + [("ridge", w) for w in (5, 15)] + \
        [("bridge", w) for w in (15, 30)]
HUBER_SPECS = {("bump", 20), ("bridge", 30), ("ridge", 15)}  # Huber rerun only here (cost)
VARIANTS = ("raw", "hp", "mold", "mold_cam", "mold_cam_hp", "huber_mold_cam")
SMOOTH = 3.0

_G = {}


def _init():
    _G["mold"] = C.RobustMold(C.fe.DEFAULT_MOLD)
    _G["sp"] = C.SurfaceParam(_G["mold"])
    _G["bl"] = BL.load()


def lift_map(kind, h, w, u, s, rng, sp, on):
    """lift (mm) per point; centre picked among on-mold points."""
    if kind == "bridge":
        fil = [f[0] * 1000 for f in sp.concave_fillets_s()]
        cand = np.zeros_like(on)
        for sf in fil:
            cand |= on & (np.abs(s - sf) < 2.0)
        idx = np.flatnonzero(cand)
        if len(idx) < 30:
            return None
        k = rng.choice(idx)
        sf = min(fil, key=lambda q: abs(q - s[k]))
        du = np.abs(u - u[k])
        along = np.clip((20.0 - du) / 5.0, 0, 1)  # 40 mm long, 5 mm taper
        across = np.clip(1 - ((s - sf) / (w / 2)) ** 2, 0, None)
        return h * along * across
    idx = np.flatnonzero(on)
    # prefer centres away from the visible edge: within the inner 50% of on-mold u/s range
    uq, sq = np.percentile(u[on], [25, 75]), np.percentile(s[on], [25, 75])
    inner = idx[(u[idx] > uq[0]) & (u[idx] < uq[1]) & (s[idx] > sq[0]) & (s[idx] < sq[1])]
    k = rng.choice(inner if len(inner) > 50 else idx)
    du, ds = u - u[k], s - s[k]
    g = lambda d: np.exp(-4 * np.log(2) * d ** 2 / w ** 2)  # noqa: E731
    if kind == "bump":
        return h * g(np.hypot(du, ds))
    if rng.random() < 0.5:
        par, perp = du, ds
    else:
        par, perp = ds, du
    return h * g(perp) * np.clip((30.0 - np.abs(par)) / 5.0, 0, 1)


def run_pipeline(ep, Z, G_r, G_h, Tp, D_seed, need_huber=True):
    mold, sp = _G["mold"], _G["sp"]
    Pc, pix = ep.cloud_cam(Z)
    out = {}
    Pw = C.xf(Pc, G_r @ Tp)
    D = C.align_standard(Pw, mold, "tukey")
    fit = mold.frac_close(Pw, D)
    if fit < C.MIN_FIT:
        D2, _ = C.align_fallback(Pw, mold, [np.eye(4), D_seed], np.random.default_rng(0))
        f2 = mold.frac_close(Pw, D2)
        if f2 > fit:
            D, fit = D2, f2
    out["fit"] = fit
    sd, cp, _, apr = mold.closest(C.xf(Pw, D))
    r = np.full(C.H * C.W, np.nan, np.float32)
    cl = np.full(C.H * C.W, -1, np.int64)
    r[pix] = sd * 1000
    on = (np.abs(sd) < C.fe.ON_MOLD_MM / 1000) & ~apr
    cl[pix] = np.where(on, sp.cells(cp), -1)
    out["resid"], out["cell"] = r.reshape(C.H, C.W), cl.reshape(C.H, C.W)
    if need_huber:
        Pw = C.xf(Pc, G_h @ Tp)
        Dh = C.align_standard(Pw, mold, "huber")
        sd, cp, _, apr = mold.closest(C.xf(Pw, Dh))
        r = np.full(C.H * C.W, np.nan, np.float32)
        r[pix] = sd * 1000
        out["resid_h"] = r.reshape(C.H, C.W)
        out["fit_h"] = mold.frac_close(Pw, Dh)
    return out


def maps(o, Bm, Bc):
    on = o["cell"] >= 0
    r = np.where(on, o["resid"], np.nan)
    m = BL.defect_frame(o["resid"], o["cell"], Bm, np.zeros_like(Bc))
    mc = BL.defect_frame(o["resid"], o["cell"], Bm, Bc)
    out = dict(raw=r, hp=BL.highpass(r), mold=m, mold_cam=mc, mold_cam_hp=BL.highpass(mc))
    if "resid_h" in o:
        out["huber_mold_cam"] = BL.defect_frame(o["resid_h"], o["cell"], Bm, Bc)
    return {k: BL.nan_gauss(v, SMOOTH) for k, v in out.items()}


def nanmax(x, m=None):
    v = x if m is None else x[m]
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else np.nan


def _sample(v, rng, n=300):
    v = v[np.isfinite(v)]
    return rng.choice(v, min(n, v.size), replace=False).round(3).tolist() if v.size else []


def do_frame(job):
    key, e, i, seed = job
    rng = np.random.default_rng(seed)
    mold, sp, bl = _G["mold"], _G["sp"], _G["bl"]
    ds, epn = key.split("/")
    ep = C.EpisodeData(ds, int(epn[2:5]))
    z = zarr.open(str(C.OUT_A / key / "align.zarr"), "r")
    G_r, G_h = np.array(z.attrs["G_tukey"]), np.array(z.attrs["G_huber"])
    Tp = ep.tag_pose(i)
    Tf = np.asarray(z["T_final"][i])
    D_seed = Tf @ np.linalg.inv(G_r @ Tp)
    Bm, Bc = bl["B_mold"][e], bl["B_cam"][e]
    Z = ep.depth(i)
    Pc, pix = ep.cloud_cam(Z)
    sd, cp, n, apr = mold.closest(C.xf(Pc, Tf))
    on = (np.abs(sd) < 0.010) & ~apr
    u, s = cp[:, 0] * 1000, sp.s_of_z(cp[:, 2]) * 1000
    ray_c = Pc / np.linalg.norm(Pc, axis=1, keepdims=True)
    cosv = -(C.xf(ray_c, np.r_[np.c_[Tf[:3, :3], np.zeros(3)], [[0, 0, 0, 1]]]) * n).sum(1)
    clean = run_pipeline(ep, Z, G_r, G_h, Tp, D_seed)
    mc = maps(clean, Bm, Bc)
    res = dict(key=key, frame=i, fit_clean=clean["fit"], noise={k: nanmax(v) for k, v in mc.items()},
               noise_px_std={k: float(np.nanstd(v)) for k, v in mc.items()},
               clean_px={k: _sample(v, rng) for k, v in mc.items()}, trials=[])
    for kind, w in SPECS:
        for h in HEIGHTS:
            L = lift_map(kind, h, w, u, s, rng, sp, on)
            if L is None:
                continue
            L = np.where(on, L, 0.0)
            t = L / 1000 / np.maximum(cosv, 0.3)
            Pn = Pc - t[:, None] * ray_c
            Zn = np.full(C.H * C.W, np.nan, np.float32)
            Zn[pix] = Pn[:, 2]
            Zn = Zn.reshape(C.H, C.W)
            fp = np.zeros(C.H * C.W, bool)
            fp[pix] = L >= 0.5 * h
            fp = fp.reshape(C.H, C.W)
            core_ = np.zeros(C.H * C.W, bool)
            core_[pix] = L >= 0.8 * h
            core_ = core_.reshape(C.H, C.W)
            if fp.sum() < 20:
                continue
            o = run_pipeline(ep, Zn, G_r, G_h, Tp, D_seed, need_huber=(kind, w) in HUBER_SPECS)
            mm = maps(o, Bm, Bc)
            tr = dict(kind=kind, w=w, h=h, npx=int(fp.sum()), fit=o["fit"], fit_h=o.get("fit_h", np.nan),
                      signal={k: nanmax(v, fp) for k, v in mm.items()},
                      core_med={k: float(np.nanmedian(mm[k][core_])) if core_.any() else np.nan for k in mm},
                      height={k: float(np.nanmedian(mm[k][core_] - mc[k][core_])) if core_.any() else np.nan
                              for k in mm})
            res["trials"].append(tr)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames-per-ep", type=int, default=12)
    p.add_argument("--max-eps", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default=str(C.OUT_A / "sensitivity.json"))
    a = p.parse_args()
    bl = BL.load()
    keys = list(bl["keys"])
    rng = np.random.default_rng(0)
    order = rng.permutation(len(keys))[: a.max_eps]
    jobs = []
    for e in sorted(order):
        z = zarr.open(str(C.OUT_A / keys[e] / "align.zarr"), "r")
        ok = np.flatnonzero((np.asarray(z["fit_final"][:]) >= C.MIN_FIT) & (np.asarray(z["fallback"][:]) == 0))
        for i in rng.choice(ok, min(a.frames_per_ep, len(ok)), replace=False):
            jobs.append((keys[e], int(e), int(i), int(rng.integers(1 << 30))))
    print(f"[sens] {len(jobs)} frames", flush=True)
    t0 = time.time()
    out = []
    with Pool(a.workers, initializer=_init) as pool:
        for k, r in enumerate(pool.imap_unordered(do_frame, jobs)):
            out.append(r)
            if k % 10 == 0:
                print(f"[sens] {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("[sens] saved", a.out)


if __name__ == "__main__":
    main()
