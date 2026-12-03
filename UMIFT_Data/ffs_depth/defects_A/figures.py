#!/usr/bin/env python3
"""Approach A, figures + summary numbers (writes PNGs and summary.json into the output dir).

    ~/miniforge3/envs/ffs/bin/python figures.py [--grid ds:ep:frame ...] [--no-sens]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import baseline as BL  # noqa: E402
import core as C  # noqa: E402
from render import CLIM, topdown_axes  # noqa: E402
from sensitivity import HUBER_SPECS  # noqa: E402

FIG = C.OUT_A / "figures"


def short(k):
    ds, ep = str(k).split("/")
    return ds.replace("stringer_v3.5_", "").replace("dagger", "dg") + "/" + ep[:5]


def fig_convergence(keys, summ):
    st = [json.load(open(C.OUT_A / k / "align_stats.json")) for k in keys]
    n = np.array([s["frames"] / s.get("huber_stride", 1) for s in st])
    cols = ["conv_huber", "conv_tukey", "conv_final"]
    lab = ["Huber 2 mm (original)", "annealed Tukey", "Tukey + multi-start fallback"]
    # episodes run with A_HUBER_STRIDE > 1 compare all three on the Huber frame subset
    v = np.array([[s["conv_huber"], s.get("conv_tukey_on_huber_frames", s["conv_tukey"]),
                   s.get("conv_final_on_huber_frames", s["conv_final"])] for s in st])
    tot = (v * n[:, None]).sum(0) / n.sum()
    fig, ax = plt.subplots(1, 2, figsize=(16, 4.5), gridspec_kw=dict(width_ratios=[4, 1.2]))
    x = np.arange(len(keys))
    for j in range(3):
        ax[0].bar(x + (j - 1) * 0.27, v[:, j], 0.27, label=f"{lab[j]} (all: {tot[j]:.1%})")
    ax[0].set_xticks(x, [short(k) for k in keys], rotation=60, fontsize=7)
    ax[0].set_ylim(0.5, 1.0)
    ax[0].set_ylabel("frames converged\n(>=50% on-mold pts within 2 mm)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].set_title(f"Per-frame mold alignment convergence, {len(keys)} episodes, {int(n.sum())} frames compared (Huber-evaluated subset)")
    fh, ff = [], []
    for k in keys:
        z = zarr.open(str(C.OUT_A / k / "align.zarr"), "r")
        fh.append(z["fit_huber"][:]), ff.append(z["fit_final"][:])
    ax[1].hist([np.concatenate(fh), np.concatenate(ff)], bins=np.linspace(0, 1, 26), label=["Huber", "final"])
    ax[1].axvline(0.5, color="k", ls=":")
    ax[1].set_xlabel("fit fraction")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "convergence.png", dpi=100)
    plt.close(fig)
    summ["convergence"] = dict(frames=int(n.sum()), huber=float(tot[0]), tukey=float(tot[1]), final=float(tot[2]),
                               per_episode={k: dict(zip(cols, map(float, r))) for k, r in zip(keys, v)})


def rms(x):
    return float(np.sqrt(np.nanmean(x ** 2)))


def fig_baseline(bl, sp, summ):
    keys = bl["keys"]
    M0, Bm0, M1, Bm1, Bc = bl["M_raw"], bl["B_mold_raw"], bl["M_camcorr"], bl["B_mold"], bl["B_cam"]
    E = len(keys)
    with np.errstate(all="ignore"):
        full = np.nanmedian(M1, 0)
        full_cam = np.nanmedian(bl["cam_ep"], 0)
    r_raw, r_m, r_mc, r_ms = [], [], [], []
    for e in range(E):
        both = np.isfinite(M0[e]) & np.isfinite(Bm0[e]) & np.isfinite(Bm1[e])
        r_raw.append(rms(np.where(both, M0[e], np.nan)))
        r_m.append(rms(np.where(both, M0[e] - Bm0[e], np.nan)))
        r_mc.append(rms(np.where(both, M1[e] - Bm1[e], np.nan)))
        if "B_mold_session" in bl:
            r_ms.append(rms(np.where(both, M1[e] - bl["B_mold_session"][e], np.nan)))
    # cross-episode correlation of raw maps (pairwise, overlapping cells)
    cors = []
    for a in range(E):
        for b in range(a + 1, E):
            m = np.isfinite(M0[a]) & np.isfinite(M0[b])
            if m.sum() > 200:
                cors.append(np.corrcoef(M0[a][m], M0[b][m])[0, 1])
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0:2])
    im = topdown_axes(ax, full, sp, f"mold baseline: median over {E} episodes (cam term removed)")
    fig.colorbar(im, ax=ax, label="mm")
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(full_cam, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
    ax.set_title("camera baseline: per-pixel median of resid - mold baseline", fontsize=9)
    fig.colorbar(im, ax=ax, label="mm")
    ax = fig.add_subplot(gs[1, 0:2])
    x = np.arange(E)
    ax.bar(x - 0.27, r_raw, 0.27, label=f"raw episode mean (median {np.median(r_raw):.2f})")
    ax.bar(x, r_m, 0.27, label=f"- LOO mold baseline ({np.median(r_m):.2f})")
    ax.bar(x + 0.27, r_mc, 0.27, label=f"cam-corrected - LOO mold baseline ({np.median(r_mc):.2f})")
    if r_ms:
        ax.plot(x + 0.27, r_ms, "k_", ms=14, mew=2, label=f"same-session LOO baseline ({np.median(r_ms):.2f})")
    ax.set_xticks(x, [short(k) for k in keys], rotation=60, fontsize=7)
    ax.set_ylabel("RMS over surface cells (mm)")
    ax.legend(fontsize=8)
    ax.set_title("episode top-down map RMS before / after baseline subtraction")
    ax = fig.add_subplot(gs[1, 2])
    ax.hist(cors, bins=20)
    ax.set_title(f"pairwise corr. of raw episode maps (median {np.median(cors):.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "baseline.png", dpi=90)
    plt.close(fig)
    summ["baseline"] = dict(episodes=E, rms_raw_median=float(np.median(r_raw)), rms_minus_mold_median=float(np.median(r_m)),
                            rms_minus_mold_cam_median=float(np.median(r_mc)),
                            rms_minus_session_baseline_median=float(np.median(r_ms)) if r_ms else None,
                            per_episode_rms={str(k): [a, b, c] for k, a, b, c in zip(keys, r_raw, r_m, r_mc)}, pair_corr_median=float(np.median(cors)),
                            cam_baseline_rms=rms(full_cam))


def fig_episode_maps(bl, sp):
    keys = bl["keys"]
    E = len(keys)
    nc = 4
    nr = int(np.ceil(E / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(5 * nc, 3.0 * nr), constrained_layout=True)
    for e, ax in enumerate(axs.ravel()):
        if e >= E:
            ax.axis("off")
            continue
        im = topdown_axes(ax, bl["M_camcorr"][e] - bl["B_mold"][e], sp, short(keys[e]))
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.colorbar(im, ax=axs, shrink=0.6, label="defect mm (episode mean - LOO baseline)")
    fig.savefig(FIG / "episode_defect_maps.png", dpi=80)
    plt.close(fig)


def frame_noise(bl, summ, n_per_ep=40):
    """Per-pixel spread of the per-frame maps on real (unmodified) converged frames."""
    rng = np.random.default_rng(1)
    vals = {k: [] for k in ("raw", "hp", "mold", "mold_cam", "mold_cam_hp")}
    for e, k in enumerate(bl["keys"]):
        z = zarr.open(str(C.OUT_A / k / "align.zarr"), "r")
        ok = np.flatnonzero(np.asarray(z["fit_final"][:]) >= C.MIN_FIT)
        for i in rng.choice(ok, min(n_per_ep, len(ok)), replace=False):
            r = np.asarray(z["resid"][i], np.float32)
            cl = np.asarray(z["cell"][i])
            r = np.where(cl >= 0, r, np.nan)
            m = BL.defect_frame(r, cl, bl["B_mold"][e], np.zeros((C.H, C.W)))
            mc = BL.defect_frame(r, cl, bl["B_mold"][e], bl["B_cam"][e])
            for kk, v in dict(raw=r, hp=BL.highpass(r), mold=m, mold_cam=mc, mold_cam_hp=BL.highpass(mc)).items():
                v = v[np.isfinite(v)]
                vals[kk].append(v[:: max(1, v.size // 3000)])
    out = {}
    for kk, v in vals.items():
        v = np.concatenate(v)
        med = np.median(v)
        out[kk] = dict(robust_std=float(1.4826 * np.median(np.abs(v - med))), std=float(np.std(v)),
                       p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)))
    summ["frame_pixel_noise_mm"] = out


def fig_sensitivity(summ, path=C.OUT_A / "sensitivity.json", fp_rates=(0.05, 0.10)):
    R = json.load(open(path))
    variants = list(R[0]["noise"].keys())
    noise = {v: np.array([r["noise"][v] for r in R]) for v in variants}
    trials = [t for r in R for t in r["trials"]]
    kinds = sorted({(t["kind"], t["w"]) for t in trials}, key=lambda q: (q[0], q[1]))
    hs = sorted({t["h"] for t in trials})
    out = dict(frames=len(R), trials=len(trials), thresholds={}, detection={}, apparent_height={}, fit_fail={})
    fpr = fp_rates[0]
    fig, axs = plt.subplots(2, 3, figsize=(18, 9))
    shown = ["raw", "mold_cam", "mold_cam_hp", "hp", "huber_mold_cam"]
    for v in variants:
        nz = noise[v][np.isfinite(noise[v])]
        out["thresholds"][v] = {f"fp{int(f * 100)}": float(np.quantile(nz, 1 - f)) for f in fp_rates}
    # frame-level (max over the frame vs max in footprint): kept as numbers only
    for v in variants:
        th = out["thresholds"][v][f"fp{int(fpr * 100)}"]
        for kind, w in sorted({(t["kind"], t["w"]) for t in trials}):
            for h in hs:
                s = np.array([t["signal"].get(v, np.nan) for t in trials if t["kind"] == kind and t["w"] == w and t["h"] == h])
                s = np.nan_to_num(s, nan=-np.inf)
                out["detection"].setdefault(v, {}).setdefault(f"{kind}_w{w}", {})[str(h)] = float(np.mean(s > th)) if len(s) else None
    # pixel-level: core median of the smoothed map vs the 95th / 99th pct of clean on-mold pixels
    out["pixel_thresholds"], out["pixel_detection_fp5"] = {}, {}
    for v in variants:
        if "clean_px" not in R[0] or v not in R[0]["clean_px"]:
            continue
        px = np.concatenate([r["clean_px"][v] for r in R])
        out["pixel_thresholds"][v] = {"fp5": float(np.quantile(px, 0.95)), "fp1": float(np.quantile(px, 0.99)),
                                      "robust_std": float(1.4826 * np.median(np.abs(px - np.median(px))))}
    for ax, kind in zip(axs[0], ("bump", "ridge", "bridge")):
        for v in ("mold_cam", "mold_cam_hp", "hp"):
            if v not in out["pixel_thresholds"]:
                continue
            th = out["pixel_thresholds"][v]["fp5"]
            for w in sorted({t["w"] for t in trials if t["kind"] == kind}):
                det = []
                for h in hs:
                    s = np.array([t["core_med"].get(v, np.nan) for t in trials if t["kind"] == kind and t["w"] == w and t["h"] == h])
                    s = np.nan_to_num(s, nan=-np.inf)
                    det.append(float(np.mean(s > th)) if len(s) else np.nan)
                    out["pixel_detection_fp5"].setdefault(v, {}).setdefault(f"{kind}_w{w}", {})[str(h)] = det[-1]
                ls = {"mold_cam": "-", "mold_cam_hp": "--", "hp": ":"}[v]
                ax.plot(hs, det, ls, marker="o", label=f"{v} w={w}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(hs, [str(h) for h in hs])
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("defect height (mm)")
        ax.set_ylabel("PER-FRAME detection @ 5% pixel FP")
        ax.set_title(f"{kind}: core median > 95th pct of clean pixels", fontsize=9)
        ax.legend(fontsize=6, ncol=2)
    # ROC-ish: detection for 2 mm and 1 mm bumps w=20 vs FP rate, per variant
    ax = axs[1, 0]
    for v in shown:
        nz = np.sort(noise[v][np.isfinite(noise[v])])
        for h, ls in ((1.0, "--"), (2.0, "-")):
            s = np.array([t["signal"].get(v, np.nan) for t in trials if t["kind"] == "bump" and t["w"] == 20 and t["h"] == h])
            s = np.nan_to_num(s, nan=-np.inf)
            ths = np.linspace(0, 8, 200)
            ax.plot([np.mean(nz > t) for t in ths], [np.mean(s > t) for t in ths], ls, label=f"{v} h={h}")
    ax.set_xlabel("frame false-positive rate")
    ax.set_ylabel("detection rate")
    ax.set_title("bump w=20 mm: FRAME-level ROC (frame max vs footprint max)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axs[1, 1]
    for v, c in (("mold_cam", "C0"), ("huber_mold_cam", "C3")):
        for kind, ls in (("bump", "-"), ("bridge", "--"), ("ridge", ":")):
            y = []
            for h in hs:
                a = np.array([t["height"].get(v, np.nan) / t["h"] for t in trials if t["kind"] == kind and t["h"] == h and (kind, t["w"]) in HUBER_SPECS])
                y.append(float(np.nanmedian(a)) if len(a) else np.nan)
            out["apparent_height"].setdefault(v, {})[kind] = dict(zip(map(str, hs), y))
            ax.plot(hs, y, ls, color=c, marker="o", label=f"{'Tukey' if v == 'mold_cam' else 'Huber'} {kind}")
    ax.axhline(1, color="k", lw=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(hs, [str(h) for h in hs])
    ax.set_xlabel("defect height (mm)")
    ax.set_ylabel("apparent / true height (core)")
    ax.set_title("how much of the defect survives alignment")
    ax.legend(fontsize=7)
    ax = axs[1, 2]
    for v in shown:
        nz = noise[v][np.isfinite(noise[v])]
        ax.hist(nz, bins=40, histtype="step", label=f"{v} (95%: {np.quantile(nz, 0.95):.1f})")
    ax.set_xlabel("clean frame max of smoothed map (mm)")
    ax.set_title("false-positive statistic on unmodified frames")
    ax.legend(fontsize=7)
    for kind in ("bump", "ridge", "bridge"):
        f = [t["fit"] < C.MIN_FIT for t in trials if t["kind"] == kind and t["h"] == 4.0]
        out["fit_fail"][f"{kind}_h4"] = float(np.mean(f)) if f else np.nan
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity.png", dpi=90)
    plt.close(fig)
    summ["sensitivity"] = out


def _grid_lift(kind, h, w, U, S, ok, sp, rng):
    """lift (mm) on the (ns,nu) grid; U,S cell-centre coords in mm; centre among ok cells."""
    if kind == "bridge":
        fil = [f[0] * 1000 for f in sp.concave_fillets_s()]
        cand = np.zeros_like(ok)
        for sf in fil:
            cand |= ok & (np.abs(S - sf) < 2.0)
        idx = np.flatnonzero(cand)
        if not len(idx):
            return None
        k = rng.choice(idx)
        sf = min(fil, key=lambda q: abs(q - S.ravel()[k]))
        along = np.clip((20.0 - np.abs(U - U.ravel()[k])) / 5.0, 0, 1)
        return h * along * np.clip(1 - ((S - sf) / (w / 2)) ** 2, 0, None)
    k = rng.choice(np.flatnonzero(ok))
    du, ds = U - U.ravel()[k], S - S.ravel()[k]
    g = lambda d: np.exp(-4 * np.log(2) * d ** 2 / w ** 2)  # noqa: E731
    if kind == "bump":
        return h * g(np.hypot(du, ds))
    par, perp = (du, ds) if rng.random() < 0.5 else (ds, du)
    return h * g(perp) * np.clip((30.0 - np.abs(par)) / 5.0, 0, 1)


def episode_sensitivity(bl, sp, summ, n_inj=40, sigma_cells=1.5):
    """Semi-synthetic EPISODE-level test on the top-down defect maps (episode mean - LOO baseline).
    Per-frame tests show alignment absorbs ~nothing (Tukey and Huber alike), so a lift L adds ~L
    to the episode cell means; it is added to each real episode map, smoothed like the clean map,
    and the core-median is compared with thresholds from the clean maps' cell distribution."""
    import cv2
    E = len(bl["keys"])
    U, S = np.meshgrid((sp.u0 + (np.arange(sp.nu) + 0.5) * C.CELL) * 1000, (np.arange(sp.ns) + 0.5) * C.CELL * 1000)
    D = [bl["M_camcorr"][e] - bl["B_mold"][e] for e in range(E)]

    def smooth(x):
        m = np.isfinite(x).astype(np.float32)
        k = int(2 * round(3 * sigma_cells) + 1)
        num = cv2.GaussianBlur(np.nan_to_num(x).astype(np.float32), (k, k), sigma_cells)
        den = cv2.GaussianBlur(m, (k, k), sigma_cells)
        with np.errstate(all="ignore"):
            o = num / den
        o[m == 0] = np.nan
        return o
    Ds = [smooth(d) for d in D]
    pooled = np.concatenate([d[np.isfinite(d)] for d in Ds])
    th = {f"fp{p}": float(np.quantile(pooled, 1 - p / 100)) for p in (1, 5)}
    rng = np.random.default_rng(3)
    res = {}
    for kind, ws in (("bump", (10, 20, 30)), ("ridge", (5, 15)), ("bridge", (15, 30))):
        for w in ws:
            for h in (0.5, 1.0, 2.0, 4.0):
                det = {k: [] for k in th}
                for _ in range(n_inj):
                    e = rng.integers(E)
                    ok = np.isfinite(D[e])
                    L = _grid_lift(kind, h, w, U, S, ok, sp, rng)
                    if L is None:
                        continue
                    core_ = (L >= 0.8 * h) & ok
                    if core_.sum() < 2:
                        continue
                    v = np.nanmedian(smooth(D[e] + L)[core_])
                    for k, t in th.items():
                        det[k].append(v > t)
                res[f"{kind}_w{w}_h{h}"] = {k: float(np.mean(x)) if x else None for k, x in det.items()}
    summ["episode_level_sensitivity"] = dict(thresholds_mm=th, clean_cell_robust_std=float(
        1.4826 * np.median(np.abs(pooled - np.median(pooled)))), detection=res, n_injections=n_inj)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, kind in zip(ax, ("bump", "ridge", "bridge")):
        for key, d in res.items():
            if not key.startswith(kind):
                continue
        ws = sorted({int(k.split("_w")[1].split("_")[0]) for k in res if k.startswith(kind)})
        for w in ws:
            for fp, ls in (("fp1", "-"), ("fp5", "--")):
                y = [res[f"{kind}_w{w}_h{h}"][fp] for h in (0.5, 1.0, 2.0, 4.0)]
                a.plot([0.5, 1, 2, 4], y, ls, marker="o", label=f"w={w} @{fp[2:]}% cell FP")
        a.set_xscale("log", base=2)
        a.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        a.set_ylim(-0.02, 1.02)
        a.set_xlabel("defect height (mm)")
        a.set_ylabel("detection rate")
        a.set_title(f"EPISODE map, {kind} (thr {th['fp1']:.2f}/{th['fp5']:.2f} mm)", fontsize=9)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity_episode_level.png", dpi=90)
    plt.close(fig)


def frame_grid(specs, bl, name):
    """rows: RGB | IR1 | FFS depth | residual | defect (mold+cam) | high-pass of defect."""
    rows = []
    keys = list(map(str, bl["keys"]))
    for sp_ in specs:
        ds, epi, fr = sp_.split(":")
        key = [k for k in keys if k.startswith(f"{ds}/ep{int(epi):03d}_")]
        if not key:
            continue
        e = keys.index(key[0])
        ep = C.EpisodeData(ds, int(epi))
        z = zarr.open(str(C.OUT_A / key[0] / "align.zarr"), "r")
        i = int(fr)
        conv = float(z["fit_final"][i])
        r = np.asarray(z["resid"][i], np.float32)
        cl = np.asarray(z["cell"][i])
        d = BL.defect_frame(r, cl, bl["B_mold"][e], bl["B_cam"][e])
        rows.append((f"{short(key[0])} f{i} fit {conv:.2f}", cv2.resize(ep.rgb(i), (C.W, C.H)),
                     np.asarray(ep.u["camera/infrared_1/frames"][i, ::2, ::2]), ep.depth(i, tool=False),
                     np.where(cl >= 0, r, np.nan), d, BL.highpass(d)))
    if not rows:
        return
    fig, axs = plt.subplots(len(rows), 6, figsize=(24, 3.3 * len(rows)), squeeze=False)
    for ax, (t, rgb, ir, dep, r, d, hp) in zip(axs, rows):
        ax[0].imshow(rgb); ax[0].set_ylabel(t, fontsize=8)
        ax[1].imshow(ir, cmap="gray")
        ax[2].imshow(dep, cmap="turbo", vmin=0.08, vmax=0.30)
        ax[3].imshow(r, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
        im = ax[4].imshow(d, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
        ax[5].imshow(hp, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
        for a in ax:
            a.set_xticks([]); a.set_yticks([])
    for a, t in zip(axs[0], ["RGB", "IR1", "FFS depth (0.08-0.30 m)", "residual to mesh (on-mold)",
                             "defect = resid - mold - cam baseline", "high-pass (sigma 12 px) of defect"]):
        a.set_title(t, fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.5, label="mm")
    fig.savefig(FIG / f"{name}.png", dpi=70, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-sens", action="store_true")
    p.add_argument("--grid", nargs="*", default=None)
    p.add_argument("--grid-name", default="frames_visible_defects")
    p.add_argument("--only-grid", action="store_true")
    a = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    bl = BL.load()
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    if a.grid:
        frame_grid(a.grid, bl, a.grid_name)
    if a.only_grid:
        return
    sp_path = C.OUT_A / "summary.json"
    summ = json.load(open(sp_path)) if sp_path.is_file() else {}
    fig_convergence(list(map(str, bl["keys"])), summ)
    fig_baseline(bl, sp, summ)
    fig_episode_maps(bl, sp)
    frame_noise(bl, summ)
    episode_sensitivity(bl, sp, summ)
    if not a.no_sens and (C.OUT_A / "sensitivity.json").is_file():
        fig_sensitivity(summ)
    sp_path.write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: v for k, v in summ.items() if k != "sensitivity"}, indent=1)[:4000])
    if "sensitivity" in summ:
        print(json.dumps(summ["sensitivity"]["thresholds"], indent=1))


if __name__ == "__main__":
    main()
