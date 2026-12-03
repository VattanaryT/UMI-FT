#!/usr/bin/env python3
"""Pick frames with the highest fillet defect score (share of fillet-band pixels > 1.5 mm) in a
time window, for the RGB | depth | defect frame grids. Prints ds:ep:frame specs."""
import sys

import numpy as np
import zarr

import baseline as BL
import core as C
from timecourse import FIL_MM, THR


def scores(bl, sp, e, stride=3):
    key = str(bl["keys"][e])
    z = zarr.open(str(C.OUT_A / key / "align.zarr"), "r")
    T = z["resid"].shape[0]
    fil = np.array([f[0] for f in sp.concave_fillets_s()])
    is_fil_row = np.min(np.abs((np.arange(sp.ns) + 0.5)[:, None] * C.CELL - fil[None]), 1) < FIL_MM / 1000
    conv = np.asarray(z["fit_final"][:]) >= C.MIN_FIT
    out = np.full(T, np.nan)
    for i in np.flatnonzero(conv)[::stride]:
        r = np.asarray(z["resid"][i], np.float32)
        cl = np.asarray(z["cell"][i])
        d = BL.defect_frame(r, cl, bl["B_mold"][e], bl["B_cam"][e])
        on = cl >= 0
        f = np.zeros_like(on)
        f[on] = is_fil_row[cl[on] // sp.nu]
        m = f & np.isfinite(d)
        if m.sum() > 300:
            out[i] = np.mean(d[m] > THR)
    return out, T


if __name__ == "__main__":
    lo, hi = float(sys.argv[1]), float(sys.argv[2])
    want = sys.argv[3:]
    bl = BL.load()
    sp = C.SurfaceParam(C.RobustMold(C.fe.DEFAULT_MOLD))
    for e, k in enumerate(map(str, bl["keys"])):
        if want and not any(w in k for w in want):
            continue
        s, T = scores(bl, sp, e)
        w = np.zeros(T, bool)
        w[int(lo * T):int(hi * T)] = True
        s2 = np.where(w, s, np.nan)
        if np.all(np.isnan(s2)):
            continue
        i = int(np.nanargmax(s2))
        ds, ep = k.split("/")
        print(f"{ds}:{int(ep[2:5])}:{i}  score {s2[i]:.2f}  episode median {np.nanmedian(s):.2f}", flush=True)
