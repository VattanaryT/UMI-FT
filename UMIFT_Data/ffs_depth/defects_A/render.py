#!/usr/bin/env python3
"""Approach A, stage 4: per-episode review outputs.

<out>/<dataset>/ep<NNN>_<stem>/
  defect.mp4          320x240, 15 fps, one frame per rgb_0 frame (first frame repeated `pad`
                      times): defect = resid - B_mold(LOO) - B_cam(LOO), RdBu_r +-CLIM mm over
                      the dimmed IR1 image; frames whose alignment failed show IR only + label
  defect_episode.png  top-down (u = fixture x, s = profile arc length): episode mean | LOO
                      mold baseline | defect (= mean - baseline)
  meta.json           colormap limits, units, description

    ~/miniforge3/envs/ffs/bin/python render.py            # all aligned episodes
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

CLIM = 3.0  # mm
LUT = (plt.get_cmap("RdBu_r")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def div_rgb(x, lim=CLIM):
    n = np.clip((np.nan_to_num(x) + lim) / (2 * lim), 0, 1)
    return LUT[(n * 255).astype(np.uint8)]


def overlay(gray, x, lim=CLIM, alpha=0.85):
    """gray (H,W) uint8 background, x (H,W) signed map -> RGB."""
    bg = np.repeat((gray.astype(np.float32) * 0.6)[..., None], 3, -1)
    col = div_rgb(x, lim).astype(np.float32)
    m = np.isfinite(x)[..., None]
    return np.where(m, alpha * col + (1 - alpha) * bg, bg).astype(np.uint8)


def topdown_axes(ax, img, sp, title, lim=CLIM, cmap="RdBu_r"):
    ext = [sp.u0 * 1000, (sp.u0 + sp.nu * C.CELL) * 1000, sp.ns * C.CELL * 1000, 0]
    im = ax.imshow(img, cmap=cmap, vmin=-lim, vmax=lim, extent=ext, interpolation="nearest")
    for f in sp.concave_fillets_s():
        ax.axhline(f[0] * 1000, color="k", lw=0.5, ls=":")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("fixture x (mm, stringer axis)", fontsize=8)
    ax.set_ylabel("s (mm along profile; operator side down)", fontsize=8)
    return im


def render_episode(e, bl, sp, mold=None):
    key = str(bl["keys"][e])
    ds, epn = key.split("/")
    ep = C.EpisodeData(ds, int(epn[2:5]))
    out = C.OUT_A / key
    z = zarr.open(str(out / "align.zarr"), "r")
    conv = np.asarray(z["fit_final"][:]) >= C.MIN_FIT
    Bm, Bc = bl["B_mold"][e], bl["B_cam"][e]
    ir = ep.u["camera/infrared_1/frames"]
    proc = np.asarray(z["processed"][:]).astype(bool) if "processed" in z else np.ones(ep.T, bool)
    v = C.fe.Mp4(out / "defect.mp4", C.W, C.H)
    im = None
    for i in range(ep.T):
        if not proc[i] and im is not None:  # frame-strided episode: hold the last processed frame
            v.write(im)
            continue
        g = np.asarray(ir[i, ::C.fe.DS, ::C.fe.DS])
        if conv[i]:
            d = BL.defect_frame(np.asarray(z["resid"][i], np.float32), np.asarray(z["cell"][i]), Bm, Bc)
            im = overlay(g, d)
        else:
            im = overlay(g, np.full((C.H, C.W), np.nan))
            cv2.putText(im, "no mold fit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 80, 80), 2)
        if i == 0:
            for _ in range(ep.pad):
                v.write(im)
        v.write(im)
    v.close()
    M = bl["M_camcorr"][e]
    D = M - Bm
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    topdown_axes(ax[0], M, sp, "episode mean residual to mesh")
    topdown_axes(ax[1], Bm, sp, "mold baseline: median of other episodes")
    im = topdown_axes(ax[2], D, sp, "defect = mean - baseline")
    fig.colorbar(im, ax=ax, shrink=0.8, label="mm (+ = above expected surface)")
    fig.suptitle(f"{key}  (approach A; frames aligned {conv[proc].mean():.0%})", fontsize=10)
    fig.savefig(out / "defect_episode.png", dpi=90)
    plt.close(fig)
    meta = dict(clim=[-CLIM, CLIM], units="mm", colormap="RdBu_r (red = above expected surface, blue = below)",
                description="Approach A: FFS depth residual to the bare mold after robust (Tukey + multi-start) "
                            "alignment, minus leave-one-out per-location mold baseline and per-pixel camera "
                            "baseline (median over other episodes).",
                frames=int(ep.T), pad=int(ep.pad), aligned_frac=float(conv[proc].mean()),
                frame_stride=int(z.attrs.get("frame_stride", 1)),
                episode_png="defect_episode.png (top-down u = fixture x, s = profile arc length)")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[render] {key} done", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=None, help="substring filter on episode keys")
    a = p.parse_args()
    bl = BL.load()
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    sp = C.SurfaceParam(mold)
    for e, k in enumerate(bl["keys"]):
        if a.only and not any(s in str(k) for s in a.only):
            continue
        render_episode(e, bl, sp)


if __name__ == "__main__":
    main()
