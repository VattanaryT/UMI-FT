#!/usr/bin/env python3
"""Approach A: does the defect map light up where the user says defects are?

Ground truth hint (user): most episodes have BRIDGING near the start of the pass (just after the
5 s start pad), wrinkles scattered throughout. For every converged frame we score:
  fillet_p95    95th pct of the defect map over pixels within +-FIL_MM (s) of a concave fillet
  fillet_frac   share of those pixels with defect > THR mm
  other_frac    share of the remaining on-mold pixels with defect > THR mm (wrinkle proxy)
for both the baseline-subtracted map and the raw residual, and plot them against normalised
episode time. Also the top-down defect map from the first EARLY share of frames vs the rest.

Writes figures/timecourse.png, figures/early_vs_late_maps.png, and summary.json["timecourse"].
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import baseline as BL  # noqa: E402
import core as C  # noqa: E402
from figures import FIG, short  # noqa: E402
from render import topdown_axes  # noqa: E402

FIL_MM = 12.0
THR = 1.5
EARLY = 0.25
STRIDE = 2
NB = 10


def main():
    bl = BL.load()
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    fil = np.array([f[0] for f in sp.concave_fillets_s()])
    is_fil_row = np.min(np.abs((np.arange(sp.ns) + 0.5)[:, None] * C.CELL - fil[None]), 1) < FIL_MM / 1000
    keys = list(map(str, bl["keys"]))
    curves = {k: np.full((len(keys), NB), np.nan) for k in
              ("fillet_p95", "fillet_frac", "other_frac", "raw_fillet_p95", "raw_fillet_frac")}
    early_late = []
    fig2, axs2 = plt.subplots(len(keys), 2, figsize=(11, 2.4 * len(keys)), constrained_layout=True)
    for e, key in enumerate(keys):
        z = zarr.open(str(C.OUT_A / key / "align.zarr"), "r")
        T = z["resid"].shape[0]
        conv = np.asarray(z["fit_final"][:]) >= C.MIN_FIT
        Bm, Bc = bl["B_mold"][e], bl["B_cam"][e]
        acc = {k: [[] for _ in range(NB)] for k in curves}
        nc = sp.ns * sp.nu
        sums = {p: (np.zeros(nc), np.zeros(nc)) for p in ("early", "late")}
        for i in np.flatnonzero(conv)[::STRIDE]:
            r = np.asarray(z["resid"][i], np.float32)
            cl = np.asarray(z["cell"][i])
            on = cl >= 0
            d = BL.defect_frame(r, cl, Bm, Bc)
            frow = np.zeros_like(on)
            frow[on] = is_fil_row[cl[on] // sp.nu]
            b = min(NB - 1, int(i / T * NB))
            fm = frow & np.isfinite(d)
            om = on & ~frow & np.isfinite(d)
            if fm.sum() > 200:
                acc["fillet_p95"][b].append(np.percentile(d[fm], 95))
                acc["fillet_frac"][b].append(np.mean(d[fm] > THR))
                acc["raw_fillet_p95"][b].append(np.percentile(r[fm], 95))
                acc["raw_fillet_frac"][b].append(np.mean(r[fm] > THR))
            if om.sum() > 200:
                acc["other_frac"][b].append(np.mean(d[om] > THR))
            m = on & np.isfinite(d) & (np.abs(r) < 10)
            s_, c_ = sums["early" if i < EARLY * T else "late"]
            np.add.at(s_, cl[m], d[m])
            np.add.at(c_, cl[m], 1)
        for k in curves:
            curves[k][e] = [np.mean(a) if len(a) else np.nan for a in acc[k]]
        maps = {p: np.where(c_ >= 20, s_ / np.maximum(c_, 1), np.nan).reshape(sp.shape) for p, (s_, c_) in sums.items()}
        for j, p in enumerate(("early", "late")):
            topdown_axes(axs2[e, j], maps[p], sp, f"{short(key)} {p} ({'first' if p == 'early' else 'last'} "
                                                 f"{EARLY if p == 'early' else 1 - EARLY:.0%})")
            axs2[e, j].set_xlabel("")
            axs2[e, j].set_ylabel("")
        # early vs late, fillet cells seen in both
        both = np.isfinite(maps["early"]) & np.isfinite(maps["late"]) & is_fil_row[:, None]
        early_late.append(dict(key=key, fillet_cells=int(both.sum()),
                               early_mean=float(np.nanmean(maps["early"][both])) if both.any() else None,
                               late_mean=float(np.nanmean(maps["late"][both])) if both.any() else None,
                               early_frac_gt=float(np.mean(maps["early"][both] > THR)) if both.any() else None,
                               late_frac_gt=float(np.mean(maps["late"][both] > THR)) if both.any() else None))
        print(early_late[-1], flush=True)
    fig2.savefig(FIG / "early_vs_late_maps.png", dpi=70)
    plt.close(fig2)
    tb = (np.arange(NB) + 0.5) / NB
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for k, a in (("fillet_frac", ax[0]), ("raw_fillet_frac", ax[0]), ("fillet_p95", ax[1]), ("raw_fillet_p95", ax[1]),
                 ("other_frac", ax[2])):
        for e in range(len(keys)):
            a.plot(tb, curves[k][e], color="C0" if "raw" not in k else "C1", alpha=0.15, lw=0.8)
        a.plot(tb, np.nanmedian(curves[k], 0), color="C0" if "raw" not in k else "C1", lw=2.5,
               label=f"{k} (median of {len(keys)} eps)")
        a.axvspan(0, EARLY, color="0.9", zorder=0)
        a.set_xlabel("normalised episode time (frame / T)")
        a.legend(fontsize=8)
    ax[0].set_title(f"share of fillet pixels (+-{FIL_MM:.0f} mm) with defect > {THR} mm")
    ax[1].set_title("95th pct over fillet pixels (mm)")
    ax[2].set_title(f"share of other on-mold pixels with defect > {THR} mm")
    fig.suptitle("user hint: bridging near the start (shaded), wrinkles throughout")
    fig.tight_layout()
    fig.savefig(FIG / "timecourse.png", dpi=90)
    plt.close(fig)
    sp_path = C.OUT_A / "summary.json"
    summ = json.load(open(sp_path)) if sp_path.is_file() else {}
    eb = int(np.ceil(EARLY * NB))
    summ["timecourse"] = dict(
        early_share=EARLY, thr_mm=THR, fillet_band_mm=FIL_MM,
        fillet_frac_early_vs_late={k: [float(np.nanmedian(curves[k][:, :eb])), float(np.nanmedian(curves[k][:, eb:]))]
                                   for k in curves},
        episodes_fillet_frac_higher_early=int(np.sum(np.nanmean(curves["fillet_frac"][:, :eb], 1) >
                                                    np.nanmean(curves["fillet_frac"][:, eb:], 1))),
        episodes_raw_fillet_frac_higher_early=int(np.sum(np.nanmean(curves["raw_fillet_frac"][:, :eb], 1) >
                                                        np.nanmean(curves["raw_fillet_frac"][:, eb:], 1))),
        n_episodes=len(keys), early_late_topdown=early_late)
    sp_path.write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ["timecourse"].items() if k != "early_late_topdown"}, indent=1))


if __name__ == "__main__":
    main()
