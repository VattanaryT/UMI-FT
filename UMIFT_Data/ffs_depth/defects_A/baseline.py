"""Approach A, stage 2 helpers: leave-one-out per-location baselines and defect maps.

Two additive baselines, both medians over OTHER episodes (leave-one-out):
  mold baseline  B_mold[e]  (ns, nu) over surface cells (u = fixture x, s = profile arc length):
                 residual that sits at a mold location in every episode (mesh/registration error)
  cam  baseline  B_cam[e]   (240, 320) per pixel: residual that sits at an image location
                 (wand intrinsics / stereo bias; the wand holds the camera at a near-constant
                 pose to the surface). Fitted on resid - B_mold, then B_mold refitted on
                 resid - B_cam (one alternation).
defect = resid - B_mold[cell] - B_cam[pixel].
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import zarr

import core as C

MIN_CNT = 20       # points per cell for an episode's cell mean to count
MIN_EPS = 3        # episodes needed for a baseline cell
FRAME_STRIDE = 2   # frames used when accumulating (speed)


def episode_dirs():
    return sorted(Path(p).parent for p in glob.glob(str(C.OUT_A / "stringer*" / "ep*" / "align_stats.json")))


def converged(z):
    return np.asarray(z["fit_final"][:]) >= C.MIN_FIT


def accumulate(z, shape, cam=None, mold=None, stride=FRAME_STRIDE):
    """Per-episode cell mean of (resid - cam[pixel]) and per-pixel median of (resid - mold[cell])."""
    ns, nu = shape
    s_sum, s_cnt = np.zeros(ns * nu), np.zeros(ns * nu)
    ok = np.flatnonzero(converged(z))[::stride]
    pix_stack = []
    for i0 in range(0, len(ok), 64):
        ids = ok[i0:i0 + 64]
        R = np.asarray(z["resid"].get_orthogonal_selection((ids, slice(None), slice(None))), np.float32)
        Cl = np.asarray(z["cell"].get_orthogonal_selection((ids, slice(None), slice(None))))
        R[(Cl < 0) | ~(np.abs(R) < 10)] = np.nan
        Rm = R - cam[None] if cam is not None else R
        m = np.isfinite(Rm)
        np.add.at(s_sum, Cl[m], Rm[m])
        np.add.at(s_cnt, Cl[m], 1)
        if mold is not None:
            bm = np.where(Cl >= 0, mold.ravel()[np.maximum(Cl, 0)], np.nan)
            pix_stack.append((R - bm).astype(np.float16))
    cell_mean = np.where(s_cnt >= MIN_CNT, s_sum / np.maximum(s_cnt, 1), np.nan).reshape(shape)
    pix_med = None
    if mold is not None:
        P = np.concatenate(pix_stack).astype(np.float32)
        cnt = np.isfinite(P).sum(0)
        with np.errstate(all="ignore"):
            pix_med = np.where(cnt >= 30, np.nanmedian(P, axis=0), np.nan)
    return cell_mean.astype(np.float32), pix_med


def loo_median(stack, e, min_n=None):
    min_n = MIN_EPS if min_n is None else min_n
    others = np.delete(stack, e, axis=0)
    n = np.isfinite(others).sum(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(others, axis=0)
    return np.where(n >= min_n, med, np.nan).astype(np.float32)


def build(out=C.OUT_A / "baseline.npz", cam_term=True):
    dirs = episode_dirs()
    keys = [f"{d.parent.name}/{d.name}" for d in dirs]
    zs = [zarr.open(str(d / "align.zarr"), "r") for d in dirs]
    shape = tuple(zs[0].attrs["grid_shape"])
    E = len(dirs)
    print(f"[baseline] {E} episodes", flush=True)
    # round 0: mold cell means (raw)
    M0 = np.stack([accumulate(z, shape)[0] for z in zs])
    Bm0 = np.stack([loo_median(M0, e) for e in range(E)])
    # cam baseline from resid - B_mold (LOO), then mold means again with cam removed
    if cam_term:
        Cp = np.stack([accumulate(z, shape, mold=np.nan_to_num(Bm0[e]))[1] for e, z in enumerate(zs)])
        Bc = np.stack([loo_median(Cp, e) for e in range(E)])
        Bc = np.nan_to_num(Bc)
        M1 = np.stack([accumulate(z, shape, cam=Bc[e])[0] for e, z in enumerate(zs)])
        Bm1 = np.stack([loo_median(M1, e) for e in range(E)])
    else:
        Cp = Bc = np.zeros((E, C.H, C.W), np.float32)
        M1, Bm1 = M0, Bm0
    # same-session variant: LOO median over episodes of the same dataset (collection day) when it
    # has >= MIN_EPS others, else the all-episode LOO median
    sess = np.array([k.split("/")[0] for k in keys])
    Bm_sess = Bm1.copy()
    for e in range(E):
        same = np.flatnonzero((sess == sess[e]) & (np.arange(E) != e))
        if len(same) >= MIN_EPS:
            with np.errstate(all="ignore"):
                med = np.nanmedian(M1[same], axis=0)
            n = np.isfinite(M1[same]).sum(0)
            Bm_sess[e] = np.where(n >= MIN_EPS, med, Bm1[e])
    np.savez_compressed(out, keys=np.array(keys), M_raw=M0, B_mold_raw=Bm0, cam_ep=Cp, B_cam=Bc, M_camcorr=M1,
                        B_mold=Bm1, B_mold_session=Bm_sess, shape=np.array(shape))
    print(f"[baseline] saved {out}", flush=True)
    return out


def load(path=C.OUT_A / "baseline.npz"):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def defect_frame(resid, cell, Bm, Bc):
    """resid (H,W) mm, cell (H,W) -> defect (H,W) mm (NaN where no baseline / off-mold)."""
    bm = np.where(cell >= 0, Bm.ravel()[np.maximum(cell, 0)], np.nan)
    return resid - bm - Bc


def nan_gauss(x, sigma):
    """NaN-aware Gaussian blur (normalised convolution)."""
    import cv2
    m = np.isfinite(x).astype(np.float32)
    v = np.nan_to_num(x).astype(np.float32)
    k = int(2 * round(3 * sigma) + 1)
    num = cv2.GaussianBlur(v, (k, k), sigma)
    den = cv2.GaussianBlur(m, (k, k), sigma)
    with np.errstate(all="ignore"):
        out = num / den
    out[(den < 0.2) | (m == 0)] = np.nan
    return out


def highpass(x, sigma=12.0):
    return x - nan_gauss(x, sigma)


if __name__ == "__main__":
    build()
