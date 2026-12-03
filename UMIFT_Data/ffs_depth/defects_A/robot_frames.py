#!/usr/bin/env python3
"""Frame grid for robot rollouts: RGB | IR1 | FFS depth | residual | defect (robot LOO mold + cam baseline).

    ~/miniforge3/envs/ffs/bin/python robot_frames.py <name-substring>:<frame> ... [--out NAME]
"""
import argparse

import cv2
import matplotlib
import numpy as np
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import baseline as BL  # noqa: E402
import core as C  # noqa: E402
import robot_common as RC  # noqa: E402
from render import CLIM  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("specs", nargs="+")
    p.add_argument("--out", default="frames_robot")
    p.add_argument("--pose", default="kin")
    a = p.parse_args()
    bl = np.load(RC.OUT_R / f"baseline_{a.pose}.npz")
    names = list(map(str, bl["names"]))
    rows = []
    for sp_ in a.specs:
        sub, fr = sp_.rsplit(":", 1)
        e = [k for k, n in enumerate(names) if sub in n][0]
        ep = RC.RobotEpisode(names[e]).load_disp()
        z = zarr.open(str(RC.OUT_R / names[e] / "align.zarr"), "r")
        i = int(fr)
        r = np.asarray(z[f"resid_{a.pose}"][i], np.float32)
        cl = np.asarray(z[f"cell_{a.pose}"][i])
        d = BL.defect_frame(r, cl, bl["B_mold"][e], bl["B_cam"][e])
        rows.append((f"{RC.short_name(names[e])} f{i} t={i / ep.T:.2f} fit {float(z[f'fit_{a.pose}'][i]):.2f}",
                     cv2.resize(ep.frame("color", i), (C.W, C.H)), ep.frame("infrared_1", i)[::2, ::2],
                     ep.depth(i, tool=False), np.where(cl >= 0, r, np.nan), d))
    fig, axs = plt.subplots(len(rows), 5, figsize=(20, 3.3 * len(rows)), squeeze=False)
    for ax, (t, rgb, ir, dep, r, d) in zip(axs, rows):
        ax[0].imshow(rgb)
        ax[0].set_ylabel(t, fontsize=8)
        ax[1].imshow(ir, cmap="gray")
        ax[2].imshow(dep, cmap="turbo", vmin=0.08, vmax=0.30)
        ax[3].imshow(r, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
        im = ax[4].imshow(d, cmap="RdBu_r", vmin=-CLIM, vmax=CLIM)
        for x in ax:
            x.set_xticks([])
            x.set_yticks([])
    for x, t in zip(axs[0], ["RGB", "IR1", "FFS depth (0.08-0.30 m)", "residual to mesh (kinematic pose)",
                             "defect = resid - robot mold - cam baseline"]):
        x.set_title(t, fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.5, label="mm")
    (RC.OUT_R / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RC.OUT_R / "figures" / f"{a.out}.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()
