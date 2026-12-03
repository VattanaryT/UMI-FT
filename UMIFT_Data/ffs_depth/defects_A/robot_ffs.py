#!/usr/bin/env python3
"""FFS disparity for robot rollouts (d405_raw IR pairs) -> A_robot/disp_cache/<episode>/disp_ffs.npz.

Same keys as ffs_episode.py (disp (T,240,320) f16 px at stride 2, fB, t_ffs) plus fB_fit (median
disparity x D405 depth, a check against the factory fB = fx * baseline that is used).

    ~/miniforge3/envs/ffs/bin/python robot_ffs.py            # all 5 episodes
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# NB: do not import core.py / robot_common here: FFS has its own top-level package named `core`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ffs_episode as fe  # noqa: E402

CONTROL_LOG = Path("/mnt/data/umidata/ft/data/control_log")
OUT_R = Path(fe.DEFAULT_OUT) / "defects" / "A_robot"
EPISODES = [l.strip().strip('",') for l in open(Path(__file__).with_name("robot_common.py"))
            if l.strip().startswith('"stringer_v3.5__hist')]


class RawEp:
    def __init__(self, name):
        self.dir = CONTROL_LOG / name / "d405_raw"
        m = json.load(open(self.dir / "manifest.json"))
        self.st = m["streams"]
        self.T = self.st["infrared_1"]["frame_count"]
        intr = m["device"]["intrinsics"]["infrared_1"]
        self.fB = intr["fx"] * abs(m["device"]["extrinsics"]["infrared_1_to_infrared_2"]["translation_m"][0])
        self.depth_scale = m["device"]["depth_scale"]
        self.mm = {}

    def frame(self, stream, i):
        if stream not in self.mm:
            self.mm[stream] = np.memmap(self.dir / f"{stream}.raw", np.uint8, "r")
        fr = self.st[stream]["frames"][i]
        a = self.mm[stream][fr["offset"]:fr["offset"] + fr["length"]]
        return a.view(np.uint16).reshape(480, 640) if stream == "depth" else a.reshape(480, 640)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", nargs="*", default=EPISODES)
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()
    ffs = fe.FFS(fe.DEFAULT_FFS_REPO, "23-36-37", 8, 192)
    DS = fe.DS
    for name in a.episodes:
        out = OUT_R / "disp_cache" / name
        if (out / "disp_ffs.npz").is_file():
            print("skip", name, flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        ep = RawEp(name)
        T = ep.T
        disp = np.zeros((T, 480 // DS, 640 // DS), np.float16)
        fit = []
        t0 = time.time()
        for s in range(0, T, a.batch):
            ids = range(s, min(T, s + a.batch))
            L = np.stack([ep.frame("infrared_1", i) for i in ids])
            R = np.stack([ep.frame("infrared_2", i) for i in ids])
            d = ffs(L, R)
            disp[s:s + len(ids)] = d[:, ::DS, ::DS]
            if s % (a.batch * 8) == 0:
                Dn = np.stack([ep.frame("depth", i) for i in ids]) * ep.depth_scale
                m = (Dn > fe.ZMIN) & (Dn < fe.ZMAX) & (d > 1)
                if m.sum() > 1000:
                    fit.append(float(np.median(d[m] * Dn[m])))
        t_ffs = (time.time() - t0) / T
        np.savez(out / "disp_ffs.npz", disp=disp, fB=ep.fB, fB_fit=float(np.median(fit)) if fit else np.nan,
                 t_ffs=t_ffs)
        print(f"{name}: {T} frames {t_ffs * 1000:.1f} ms/frame, fB factory {ep.fB:.4f} fit "
              f"{np.median(fit) if fit else np.nan:.4f}", flush=True)


if __name__ == "__main__":
    main()
