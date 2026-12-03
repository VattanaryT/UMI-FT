#!/usr/bin/env python3
"""FFS disparity only (pass 1 of ffs_episode.py) for extra episodes -> disp_ffs.npz cache.

Writes <out-root>/disp_cache/<dataset>/ep<NNN>_<stem>/disp_ffs.npz with the same keys as
ffs_episode.py (disp (T,240,320) f16 px at stride 2, fB px*m, t_ffs s/frame). No geometry,
no videos: approach A only needs the disparity.

    ~/miniforge3/envs/ffs/bin/python run_ffs_disp.py --dataset-dir .../stringer_v3.5_base --episodes 5 10
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ffs_episode as fe  # noqa: E402

DEFAULT_OUT = "/mnt/data/umidata/ft/ffs_depth_proto/defects/A"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--out-root", default=DEFAULT_OUT)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    ffs = fe.FFS(fe.DEFAULT_FFS_REPO, "23-36-37", 8, 192)
    ds = Path(a.dataset_dir)
    unified = sorted(glob.glob(str(ds / "zarr" / "*_unified.zarr")))
    for idx in a.episodes:
        stem = Path(unified[idx]).name.replace("_unified.zarr", "")
        out = Path(a.out_root) / "disp_cache" / ds.name / f"ep{idx:03d}_{stem}"
        if (out / "disp_ffs.npz").is_file():
            print("skip", out, flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        cam = zarr.open(unified[idx], "r")["camera"]
        T = cam["infrared_1/frames"].shape[0]
        disp = np.zeros((T, 480 // fe.DS, 640 // fe.DS), np.float16)
        fit = []
        t0 = time.time()
        for s in range(0, T, a.batch):
            L = np.asarray(cam["infrared_1/frames"][s:s + a.batch])
            R = np.asarray(cam["infrared_2/frames"][s:s + a.batch])
            d = ffs(L, R)
            disp[s:s + a.batch] = d[:, ::fe.DS, ::fe.DS]
            if s % (a.batch * 8) == 0:
                Dn = np.asarray(cam["depth/frames"][s:s + a.batch]) * fe.DEPTH_SCALE
                m = (Dn > fe.ZMIN) & (Dn < fe.ZMAX) & (d > 1)
                if m.sum() > 1000:
                    fit.append(float(np.median(d[m] * Dn[m])))
        t_ffs = (time.time() - t0) / T
        fB = float(np.median(fit)) if fit else fe.BASELINE_M * 390.32
        np.savez(out / "disp_ffs.npz", disp=disp, fB=fB, t_ffs=t_ffs)
        print(f"{ds.name} ep{idx} {stem}: {T} frames, {t_ffs*1000:.1f} ms/frame, fB {fB:.4f}", flush=True)


if __name__ == "__main__":
    main()
