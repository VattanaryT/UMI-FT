#!/usr/bin/env python3
"""Approach A on robot rollouts, step 3: baselines, defect maps, per-frame noise, bridging metric,
injected-defect sensitivity, videos and figures. Needs calib.json + robot_align.py outputs.

Baselines (mold surface grid (u, s), as the handheld pipeline):
  hand   median of the 20 handheld episode maps (baseline.npz M_camcorr), applied as is
  robot  leave-one-out median of the other robot episodes (needs >= 3 others per cell)
  cam    per-pixel LOO median of (resid - mold baseline) over the other robot episodes
Writes A_robot/metrics.json, A_robot/figures/*.png, and per episode defect.mp4 / defect_episode.png /
meta.json (frame index = d405_raw frame index, no start pad).

    ~/miniforge3/envs/ffs/bin/python robot_report.py [--pose kin|ref] [--no-video]
"""
from __future__ import annotations

import argparse
import json

import cv2
import matplotlib
import numpy as np
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import baseline as BL  # noqa: E402
import core as C  # noqa: E402
import robot_common as RC  # noqa: E402
from render import CLIM, overlay, topdown_axes  # noqa: E402
from timecourse import FIL_MM, THR  # noqa: E402

FIG = RC.OUT_R / "figures"


def rstd(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else None


def rms(x):
    return float(np.sqrt(np.nanmean(x ** 2)))


def handheld_reference(n_eps=6, n_frames=60):
    """handheld analog of 'single calibration, no per-frame correction': fit under G_tukey @ tag pose,
    plus the size of the per-frame correction the handheld pipeline applied."""
    bl = BL.load()
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    rng = np.random.default_rng(0)
    fits, ct, cr, meds, nsh = [], [], [], [], []
    for k in list(map(str, bl["keys"]))[::max(1, len(bl["keys"]) // n_eps)][:n_eps]:
        ds, epn = k.split("/")
        ep = C.EpisodeData(ds, int(epn[2:5]))
        z = zarr.open(str(C.OUT_A / k / "align.zarr"), "r")
        G = np.array(z.attrs["G_tukey"])
        ff = np.asarray(z["fit_final"][:])
        ok = np.flatnonzero(np.isfinite(ff))
        for i in rng.choice(ok, min(n_frames, len(ok)), replace=False):
            Pc, _ = ep.cloud_cam(ep.depth(i))
            if len(Pc) < 500:
                continue
            Pc = Pc[:: max(1, len(Pc) // 6000)]
            T0 = G @ ep.tag_pose(i)
            Pw = C.xf(Pc, T0)
            sd, _, _, apr = mold.closest(Pw)
            on = (np.abs(sd) < 0.015) & ~apr
            fits.append(np.mean(np.abs(sd[on]) < 0.002) if on.sum() > 50 else 0.0)
            if on.sum() > 50:
                meds.append(np.median(sd[on]) * 1000)
            if ff[i] >= C.MIN_FIT:
                Tf = np.asarray(z["T_final"][i])
                sd2, _, _, apr2 = mold.closest(C.xf(Pc, Tf))
                on2 = (np.abs(sd2) < 0.015) & ~apr2
                if on.sum() > 50 and on2.sum() > 50:
                    nsh.append(abs(np.median(sd2[on2]) - np.median(sd[on])) * 1000)
                D = Tf @ np.linalg.inv(T0)
                c = Pw.mean(0)
                ct.append(np.linalg.norm(C.xf(c[None], D)[0] - c) * 1000)
                cr.append(C.rot_deg(D))
    fits = np.array(fits)
    return dict(frames=len(fits), conv_global_only=float(np.mean(fits >= C.MIN_FIT)), median_fit_global_only=float(np.median(fits)),
                median_signed_mm=float(np.median(meds)), p5_p95_signed_mm=[float(np.percentile(meds, 5)), float(np.percentile(meds, 95))],
                corr_t_mm_median=float(np.median(ct)), corr_t_mm_p95=float(np.percentile(ct, 95)),
                corr_r_deg_median=float(np.median(cr)), corr_r_deg_p95=float(np.percentile(cr, 95)),
                normal_shift_mm_median=float(np.median(nsh)), normal_shift_mm_p95=float(np.percentile(nsh, 95)),
                conv_after_refine_and_fallback=0.907, note="conv_after_refine_and_fallback from figures/summary.json (20 eps)")


def cell_means(z, key, conv, cam=None, stride=2, shape=None):
    ns, nu = shape
    s_, c_ = np.zeros(ns * nu), np.zeros(ns * nu)
    ids = np.flatnonzero(conv)[::stride]
    for i0 in range(0, len(ids), 64):
        b = ids[i0:i0 + 64]
        R = np.asarray(z[f"resid_{key}"].get_orthogonal_selection((b, slice(None), slice(None))), np.float32)
        Cl = np.asarray(z[f"cell_{key}"].get_orthogonal_selection((b, slice(None), slice(None))))
        R[(Cl < 0) | ~(np.abs(R) < 10)] = np.nan
        if cam is not None:
            R = R - cam[None]
        m = np.isfinite(R)
        np.add.at(s_, Cl[m], R[m])
        np.add.at(c_, Cl[m], 1)
    return np.where(c_ >= BL.MIN_CNT, s_ / np.maximum(c_, 1), np.nan).reshape(shape).astype(np.float32)


def pixel_median(z, key, conv, Bm, stride=3):
    ids = np.flatnonzero(conv)[::stride]
    st = []
    for i0 in range(0, len(ids), 64):
        b = ids[i0:i0 + 64]
        R = np.asarray(z[f"resid_{key}"].get_orthogonal_selection((b, slice(None), slice(None))), np.float32)
        Cl = np.asarray(z[f"cell_{key}"].get_orthogonal_selection((b, slice(None), slice(None))))
        bm = np.where(Cl >= 0, np.nan_to_num(Bm).ravel()[np.maximum(Cl, 0)], np.nan)
        R[(Cl < 0) | ~(np.abs(R) < 10)] = np.nan
        st.append((R - bm).astype(np.float16))
    P = np.concatenate(st).astype(np.float32)
    with np.errstate(all="ignore"):
        return np.where(np.isfinite(P).sum(0) >= 30, np.nanmedian(P, 0), np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pose", default="kin", choices=["kin", "ref"])
    p.add_argument("--no-video", action="store_true")
    a = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    key = a.pose
    names = RC.EPISODES
    E = len(names)
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    shape = sp.shape
    cal = json.load(open(RC.OUT_R / "calib.json"))
    zs = [zarr.open(str(RC.OUT_R / n / "align.zarr"), "r") for n in names]
    stats = [json.load(open(RC.OUT_R / n / "stats.json")) for n in names]
    convs = [np.asarray(z[f"fit_{key}"][:]) >= C.MIN_FIT for z in zs]
    met = dict(pose_variant=key, calibration={k: cal["global"][k] for k in ("X", "X_minus_wand", "F")},
               calibration_score=dict(before=cal["global"]["score_before"], after=cal["global"]["score_after"]),
               per_episode_calibration=cal["per_episode"], dt_scan=cal["dt_scan"], dt_used=cal.get("dt_used", 0.0),
               episodes={RC.short_name(n): s for n, s in zip(names, stats)})
    tot = sum(s["frames_with_cloud"] for s in stats)
    met["pose_stability"] = dict(
        frames=tot,
        conv_kin=sum(s["conv_kin"] * s["frames_with_cloud"] for s in stats) / tot,
        conv_ref=sum(s["conv_ref"] * s["frames_with_cloud"] for s in stats) / tot)
    allz = lambda k: np.concatenate([np.asarray(z[k][:]) for z in zs])  # noqa: E731
    for k in ("fit_kin", "fit_ref", "corr_t_mm", "corr_r_deg", "med_kin_mm", "med_ref_mm"):
        v = allz(k)
        v = v[np.isfinite(v)]
        met["pose_stability"][k] = dict(median=float(np.median(v)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    ns = np.abs(allz("med_ref_mm") - allz("med_kin_mm"))
    ns = ns[np.isfinite(ns)]
    met["pose_stability"]["normal_shift_mm"] = dict(median=float(np.median(ns)), p95=float(np.percentile(ns, 95)),
                                                    note="|median signed distance after - before per-frame refine|")
    print("[robot-report] handheld reference ...", flush=True)
    met["handheld_reference"] = handheld_reference()
    # ---------------------------------------------------------------- baselines
    bl = BL.load()
    with np.errstate(all="ignore"):
        B_hand = np.nanmedian(bl["M_camcorr"], 0)
    M0 = np.stack([cell_means(z, key, c, shape=shape) for z, c in zip(zs, convs)])
    Bm0 = np.stack([BL.loo_median(M0, e) for e in range(E)])
    Cp = np.stack([pixel_median(z, key, c, Bm0[e]) for e, (z, c) in enumerate(zip(zs, convs))])
    Bc = np.nan_to_num(np.stack([BL.loo_median(Cp, e) for e in range(E)]))
    M1 = np.stack([cell_means(z, key, c, cam=Bc[e], shape=shape) for e, (z, c) in enumerate(zip(zs, convs))])
    Bm = np.stack([BL.loo_median(M1, e) for e in range(E)])
    np.savez_compressed(RC.OUT_R / f"baseline_{key}.npz", names=np.array(names), M_raw=M0, M_camcorr=M1, B_mold=Bm,
                        B_cam=Bc, B_hand=B_hand)
    tr = {}
    for e, n in enumerate(names):
        m = np.isfinite(M0[e]) & np.isfinite(B_hand) & np.isfinite(Bm[e])
        tr[RC.short_name(n)] = dict(cells=int(m.sum()), corr_with_hand_baseline=float(np.corrcoef(M0[e][m], B_hand[m])[0, 1]),
                                    corr_with_robot_loo=float(np.corrcoef(M0[e][m], Bm0[e][m])[0, 1]),
                                    rms_raw=rms(np.where(m, M0[e], np.nan)),
                                    rms_minus_hand=rms(np.where(m, M0[e] - B_hand, np.nan)),
                                    rms_minus_hand_offset=rms(np.where(m, M0[e] - B_hand - np.nanmedian((M0[e] - B_hand)[m]), np.nan)),
                                    rms_minus_robot_loo=rms(np.where(m, M1[e] - Bm[e], np.nan)),
                                    median_offset_vs_hand=float(np.nanmedian((M0[e] - B_hand)[m])))
    met["baseline_transfer"] = tr
    met["cam_baseline_rms"] = rms(np.nanmedian(Cp, 0))
    print(json.dumps(tr, indent=1), flush=True)
    # ---------------------------------------------------------------- per-frame noise & bridging metric
    fil = np.array([f[0] for f in sp.concave_fillets_s()])
    is_fil_row = np.min(np.abs((np.arange(sp.ns) + 0.5)[:, None] * C.CELL - fil[None]), 1) < FIL_MM / 1000
    rng = np.random.default_rng(0)
    vals = {k: [] for k in ("raw", "hand", "robot", "robot_cam", "robot_cam_hp")}
    NB = 10
    curves = {k: np.full((E, NB), np.nan) for k in ("fillet_frac", "other_frac", "fillet_frac_hand")}
    clean_px, frames_for_sens = [], []
    for e, (z, c) in enumerate(zip(zs, convs)):
        T = len(c)
        acc = {k: [[] for _ in range(NB)] for k in curves}
        for i in np.flatnonzero(c)[::3]:
            r = np.asarray(z[f"resid_{key}"][i], np.float32)
            cl = np.asarray(z[f"cell_{key}"][i])
            on = cl >= 0
            r = np.where(on, r, np.nan)
            dh = BL.defect_frame(r, cl, B_hand, np.zeros((C.H, C.W)))
            dr = BL.defect_frame(r, cl, Bm[e], np.zeros((C.H, C.W)))
            drc = BL.defect_frame(r, cl, Bm[e], Bc[e])
            hp = BL.highpass(drc)
            if rng.random() < 0.3:
                for k, v in dict(raw=r, hand=dh, robot=dr, robot_cam=drc, robot_cam_hp=hp).items():
                    v = v[np.isfinite(v)]
                    vals[k].append(v[:: max(1, v.size // 2000)])
                frames_for_sens.append((e, int(i)))
            f = np.zeros_like(on)
            f[on] = is_fil_row[cl[on] // sp.nu]
            b = min(NB - 1, int(i / T * NB))
            fm, om = f & np.isfinite(drc), on & ~f & np.isfinite(drc)
            if fm.sum() > 200:
                acc["fillet_frac"][b].append(np.mean(drc[fm] > THR))
                acc["fillet_frac_hand"][b].append(np.mean(dh[fm & np.isfinite(dh)] > THR))
            if om.sum() > 200:
                acc["other_frac"][b].append(np.mean(drc[om] > THR))
        for k in curves:
            curves[k][e] = [np.mean(x) if x else np.nan for x in acc[k]]
    met["frame_pixel_noise_mm"] = {k: dict(robust_std=rstd(np.concatenate(v)),
                                           p95=float(np.percentile(np.concatenate(v), 95)),
                                           p99=float(np.percentile(np.concatenate(v), 99))) for k, v in vals.items()}
    met["frame_pixel_noise_mm_handheld"] = {"mold_cam": 1.11, "mold_cam_hp": 0.50, "note": "figures/summary.json"}
    eb = 2  # first 20%
    met["bridging_timecourse"] = {k: dict(early=float(np.nanmedian(curves[k][:, :eb])), late=float(np.nanmedian(curves[k][:, eb:])),
                                          per_episode_early_gt_late=int(np.sum(np.nanmean(curves[k][:, :eb], 1) > np.nanmean(curves[k][:, eb:], 1))))
                                  for k in curves}
    # ---------------------------------------------------------------- injected-defect sensitivity (no realignment needed)
    sens = sensitivity(zs, key, frames_for_sens, Bm, Bc, sp, met)
    # ---------------------------------------------------------------- figures
    figures(met, zs, key, M0, M1, Bm, B_hand, curves, sp, names, sens, cal)
    (RC.OUT_R / "metrics.json").write_text(json.dumps(met, indent=2))
    print("[robot-report] metrics saved", flush=True)
    if not a.no_video:
        for e, n in enumerate(names):
            render(e, n, zs[e], convs[e], key, Bm[e], Bc[e], M1[e], sp)


def lift(kind, h, w, u, s, rng, sp, ok):
    """lift (mm) on per-pixel surface coords u, s (mm); None if no place for it."""
    if kind == "bridge":
        fil = [f[0] * 1000 for f in sp.concave_fillets_s()]
        cand = np.zeros_like(ok)
        for sf in fil:
            cand |= ok & (np.abs(s - sf) < 2.0)
        idx = np.flatnonzero(cand)
        if len(idx) < 30:
            return None
        k = rng.choice(idx)
        sf = min(fil, key=lambda q: abs(q - s.ravel()[k]))
        return h * np.clip((20.0 - np.abs(u - u.ravel()[k])) / 5.0, 0, 1) * np.clip(1 - ((s - sf) / (w / 2)) ** 2, 0, None)
    idx = np.flatnonzero(ok)
    k = rng.choice(idx)
    du, ds = u - u.ravel()[k], s - s.ravel()[k]
    g = lambda d: np.exp(-4 * np.log(2) * d ** 2 / w ** 2)  # noqa: E731
    if kind == "bump":
        return h * g(np.hypot(du, ds))
    par, perp = (du, ds) if rng.random() < 0.5 else (ds, du)
    return h * g(perp) * np.clip((30.0 - np.abs(par)) / 5.0, 0, 1)


def sensitivity(zs, key, frames, Bm, Bc, sp, met, n_frames=150):
    """With a fixed (kinematic) pose a lift adds to the residual one-for-one (no alignment can absorb
    it), so defects are added in residual space at the pixels' surface coordinates. Detection: core
    median of the smoothed (sigma 3 px) map > 95th / 99th pct of clean smoothed pixels."""
    rng = np.random.default_rng(5)
    sel = [frames[k] for k in rng.choice(len(frames), min(n_frames, len(frames)), replace=False)]
    clean = {v: [] for v in ("robot_cam", "robot_cam_hp")}
    trials = []
    specs = [("bump", w) for w in (5, 10, 20, 30)] + [("ridge", w) for w in (5, 15)] + [("bridge", w) for w in (15, 30)]
    for e, i in sel:
        z = zs[e]
        r = np.asarray(z[f"resid_{key}"][i], np.float32)
        cl = np.asarray(z[f"cell_{key}"][i])
        ok = cl >= 0
        r = np.where(ok, r, np.nan)
        iu, is_ = cl % sp.nu, cl // sp.nu
        u = np.where(ok, (sp.u0 + (iu + 0.5) * C.CELL) * 1000, np.nan)
        s = np.where(ok, (is_ + 0.5) * C.CELL * 1000, np.nan)
        d0 = BL.defect_frame(r, cl, Bm[e], Bc[e])
        maps0 = dict(robot_cam=BL.nan_gauss(d0, 3.0), robot_cam_hp=BL.nan_gauss(BL.highpass(d0), 3.0))
        for v, m in maps0.items():
            x = m[np.isfinite(m)]
            clean[v].append(rng.choice(x, min(400, x.size), replace=False) if x.size else x)
        for kind, w in specs:
            for h in (0.5, 1.0, 2.0, 4.0):
                L = lift(kind, h, w, np.nan_to_num(u), np.nan_to_num(s), rng, sp, ok & np.isfinite(d0))
                if L is None:
                    continue
                L = np.where(ok, L, 0)
                core_ = (L >= 0.8 * h) & np.isfinite(d0)
                if core_.sum() < 10:
                    continue
                d1 = d0 + L
                m1 = dict(robot_cam=BL.nan_gauss(d1, 3.0), robot_cam_hp=BL.nan_gauss(BL.highpass(d1), 3.0))
                trials.append(dict(kind=kind, w=w, h=h, core={v: float(np.nanmedian(m1[v][core_])) for v in m1}))
    thr = {v: {"fp5": float(np.quantile(np.concatenate(x), 0.95)), "fp1": float(np.quantile(np.concatenate(x), 0.99))}
           for v, x in clean.items()}
    det = {}
    for v in thr:
        for fp in ("fp5", "fp1"):
            for kind, w in specs:
                for h in (0.5, 1.0, 2.0, 4.0):
                    c = [t["core"][v] for t in trials if t["kind"] == kind and t["w"] == w and t["h"] == h]
                    det.setdefault(v, {}).setdefault(fp, {}).setdefault(f"{kind}_w{w}", {})[str(h)] = \
                        float(np.mean(np.nan_to_num(c, nan=-99) > thr[v][fp])) if c else None
    met["sensitivity_per_frame"] = dict(frames=len(sel), trials=len(trials), thresholds_mm=thr, detection=det,
                                        handheld_same_metric_fp5={"mold_cam_hp": "4 mm: 13-48%, 2 mm: <=11% (with realignment)"})
    return dict(thr=thr, det=det, specs=specs)


def figures(met, zs, key, M0, M1, Bm, B_hand, curves, sp, names, sens, cal):
    E = len(names)
    # pose stability
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    fk, fr = [np.concatenate([np.asarray(z[k][:]) for z in zs]) for k in ("fit_kin", "fit_ref")]
    hr = met["handheld_reference"]
    ax[0].hist([fk[np.isfinite(fk)], fr[np.isfinite(fr)]], bins=np.linspace(0, 1, 26),
               label=[f"robot kinematics + 1 calib ({met['pose_stability']['conv_kin']:.1%} >= 0.5)",
                      f"+ per-frame refine ({met['pose_stability']['conv_ref']:.1%})"])
    ax[0].axvline(0.5, color="k", ls=":")
    ax[0].set_title(f"fit fraction; handheld tag pose + global corr: {hr['conv_global_only']:.1%}, after refine 90.7%", fontsize=8)
    ax[0].legend(fontsize=7)
    ct, cr = [np.concatenate([np.asarray(z[k][:]) for z in zs]) for k in ("corr_t_mm", "corr_r_deg")]
    ax[1].hist(ct[np.isfinite(ct)], bins=np.linspace(0, 20, 41))
    ax[1].set_title(f"per-frame correction still found (robot): median {np.nanmedian(ct):.1f} mm / "
                    f"{np.nanmedian(cr):.2f} deg\nhandheld: {hr['corr_t_mm_median']:.1f} mm / {hr['corr_r_deg_median']:.2f} deg", fontsize=8)
    ax[1].set_xlabel("correction at cloud centroid (mm)")
    for e, z in enumerate(zs):
        mk = np.asarray(z["med_kin_mm"][:])
        ax[2].plot(np.arange(len(mk)) / len(mk), mk, lw=0.5, label=RC.short_name(names[e]))
    ax[2].set_ylim(-6, 6)
    ax[2].set_title("median signed distance of on-mold points, kinematic pose (mm)", fontsize=8)
    ax[2].set_xlabel("normalised episode time")
    ax[2].legend(fontsize=6)
    pe = cal["per_episode"]
    ks = list(pe.keys())
    ax[3].bar(np.arange(len(ks)) - 0.2, [pe[k]["camera_pose_vs_global_mm"] for k in ks], 0.4, label="mm")
    ax[3].bar(np.arange(len(ks)) + 0.2, [pe[k]["camera_pose_vs_global_deg"] * 10 for k in ks], 0.4, label="deg x10")
    ax[3].set_xticks(range(len(ks)), ks, rotation=30, fontsize=7)
    ax[3].set_title("per-episode calibration vs global: camera pose difference (median over frames)", fontsize=8)
    ax[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "pose_stability.png", dpi=90)
    plt.close(fig)
    # baseline transfer + episode maps
    fig, axs = plt.subplots(E + 1, 3, figsize=(17, 3.2 * (E + 1)), constrained_layout=True)
    topdown_axes(axs[0, 0], B_hand, sp, "handheld baseline (median of 20 wand episodes)")
    with np.errstate(all="ignore"):
        topdown_axes(axs[0, 1], np.nanmedian(M0, 0), sp, "robot: median of 5 raw episode maps")
    axs[0, 2].axis("off")
    tr = met["baseline_transfer"]
    for e, n in enumerate(names):
        sn = RC.short_name(n)
        topdown_axes(axs[e + 1, 0], M0[e], sp, f"{sn} raw episode mean")
        topdown_axes(axs[e + 1, 1], M0[e] - B_hand, sp, f"- handheld baseline (RMS {tr[sn]['rms_minus_hand']:.2f})")
        im = topdown_axes(axs[e + 1, 2], M1[e] - Bm[e], sp, f"- robot LOO baseline (RMS {tr[sn]['rms_minus_robot_loo']:.2f})")
    for a_ in axs.ravel():
        a_.set_xlabel("")
        a_.set_ylabel("")
    fig.colorbar(im, ax=axs, shrink=0.4, label="mm")
    fig.savefig(FIG / "baseline_transfer_and_episode_maps.png", dpi=70)
    plt.close(fig)
    # bridging timecourse
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    tb = (np.arange(10) + 0.5) / 10
    for k, a_ in (("fillet_frac", ax[0]), ("fillet_frac_hand", ax[0]), ("other_frac", ax[1])):
        for e in range(E):
            a_.plot(tb, curves[k][e], alpha=0.25, color="C1" if "hand" in k else "C0")
        a_.plot(tb, np.nanmedian(curves[k], 0), lw=2.5, color="C1" if "hand" in k else "C0", label=k)
        a_.axvspan(0, 0.2, color="0.9", zorder=0)
        a_.legend(fontsize=8)
        a_.set_xlabel("normalised episode time")
    ax[0].set_title(f"share of fillet pixels with defect > {THR} mm (robot)")
    ax[1].set_title("other on-mold pixels")
    fig.tight_layout()
    fig.savefig(FIG / "bridging_timecourse.png", dpi=90)
    plt.close(fig)
    # sensitivity
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
    hs = [0.5, 1.0, 2.0, 4.0]
    for a_, kind in zip(axs, ("bump", "ridge", "bridge")):
        for v, ls in (("robot_cam", "-"), ("robot_cam_hp", "--")):
            for kk, w in sens["specs"]:
                if kk != kind:
                    continue
                y = [sens["det"][v]["fp5"][f"{kind}_w{w}"][str(h)] for h in hs]
                a_.plot(hs, y, ls, marker="o", label=f"{v} w={w}")
        a_.set_xscale("log", base=2)
        a_.set_xticks(hs, ["0.5", "1", "2", "4"])
        a_.set_ylim(-0.02, 1.02)
        a_.set_title(f"robot per-frame, {kind}: core median > 95th pct clean", fontsize=9)
        a_.set_xlabel("height (mm)")
        a_.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity_per_frame.png", dpi=90)
    plt.close(fig)


def render(e, name, z, conv, key, Bm, Bc, M1, sp):
    ep = RC.RobotEpisode(name)
    out = RC.OUT_R / name
    v = C.fe.Mp4(out / "defect.mp4", C.W, C.H)
    for i in range(ep.T):
        g = ep.frame("infrared_1", i)[::C.fe.DS, ::C.fe.DS]
        if conv[i]:
            d = BL.defect_frame(np.asarray(z[f"resid_{key}"][i], np.float32), np.asarray(z[f"cell_{key}"][i]), Bm, Bc)
            im = overlay(g, d)
        else:
            im = overlay(g, np.full((C.H, C.W), np.nan))
            cv2.putText(im, "no mold fit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 80), 2)
        v.write(im)
    v.close()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    topdown_axes(ax[0], M1, sp, "episode mean residual (cam term removed)")
    topdown_axes(ax[1], Bm, sp, "robot LOO mold baseline (other robot episodes)")
    im = topdown_axes(ax[2], M1 - Bm, sp, "defect = mean - baseline")
    fig.colorbar(im, ax=ax, shrink=0.8, label="mm (+ = above expected surface)")
    fig.suptitle(f"{name}\n(approach A, robot kinematics + single hand-eye/fixture calibration, pose={key}; "
                 f"frames fitting {conv.mean():.0%})", fontsize=9)
    fig.savefig(out / "defect_episode.png", dpi=90)
    plt.close(fig)
    meta = dict(clim=[-CLIM, CLIM], units="mm", colormap="RdBu_r (red = above expected surface, blue = below)",
                description=f"Approach A on a robot rollout: FFS depth residual to the bare mold with the camera posed by "
                            f"UR kinematics + one shared hand-eye/fixture calibration ({'no per-frame correction' if key == 'kin' else 'per-frame refined'}), "
                            f"minus leave-one-out robot mold baseline and per-pixel camera baseline.",
                frames=int(ep.T), frame_index="d405_raw frame index (no start pad)", aligned_frac=float(conv.mean()),
                pose=key, episode_png="defect_episode.png (top-down u = fixture x, s = profile arc length)")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[robot-report] rendered {RC.short_name(name)}", flush=True)


if __name__ == "__main__":
    main()
