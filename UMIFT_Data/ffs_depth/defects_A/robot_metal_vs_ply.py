#!/usr/bin/env python3
"""Split the residual by surface type using IR1 brightness: bright = bare aluminium mold (pure error
floor: pose + stereo + mesh), dark = carbon ply (ply height + defects). Robot (kinematic pose,
one calibration) vs handheld (tag pose + per-frame refinement). Adds metrics.json["metal_vs_ply"]
and figures/metal_vs_ply.png.
"""
import json

import matplotlib
import numpy as np
import zarr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import baseline as BL  # noqa: E402
import core as C  # noqa: E402
import robot_common as RC  # noqa: E402

BRIGHT, DARK = 110, 45  # IR1 grey levels (stride-2 pixels)


def collect(get, n, rng, Bm=None):
    out = {"metal": [], "ply": [], "metal_frame_med": [], "ply_frame_med": [], "metal_frame_rstd": []}
    for e, i, ir, r, cl in get(n, rng):
        on = (cl >= 0) & np.isfinite(r) & (np.abs(r) < 15)
        if Bm is not None:
            r = BL.defect_frame(r, cl, Bm[e], np.zeros_like(r))
            on &= np.isfinite(r)
        for k, m in (("metal", on & (ir > BRIGHT)), ("ply", on & (ir < DARK))):
            if m.sum() > 300:
                v = r[m]
                out[k].append(v[:: max(1, v.size // 1500)])
                out[f"{k}_frame_med"].append(np.median(v))
                if k == "metal":
                    out["metal_frame_rstd"].append(1.4826 * np.median(np.abs(v - np.median(v))))
    res = {}
    for k in ("metal", "ply"):
        v = np.concatenate(out[k]) if out[k] else np.zeros(1)
        res[k] = dict(frames=len(out[f"{k}_frame_med"]), median_mm=float(np.median(v)),
                      robust_std_mm=float(1.4826 * np.median(np.abs(v - np.median(v)))),
                      p5_p95_mm=[float(np.percentile(v, 5)), float(np.percentile(v, 95))],
                      frame_median_spread_std_mm=float(np.std(out[f"{k}_frame_med"])) if out[f"{k}_frame_med"] else None)
    res["metal"]["within_frame_robust_std_median_mm"] = float(np.median(out["metal_frame_rstd"])) if out["metal_frame_rstd"] else None
    return res, out


def main():
    rng = np.random.default_rng(0)
    names = RC.EPISODES
    rz = [zarr.open(str(RC.OUT_R / n / "align.zarr"), "r") for n in names]
    reps = [RC.RobotEpisode(n) for n in names]
    blr = np.load(RC.OUT_R / "baseline_kin.npz")

    def robot_get(n, rng):
        for _ in range(n):
            e = rng.integers(len(names))
            ok = np.flatnonzero(np.asarray(rz[e]["fit_kin"][:]) >= 0)  # all frames with a cloud, no gate
            i = int(rng.choice(ok))
            yield e, i, reps[e].frame("infrared_1", i)[::2, ::2], np.asarray(rz[e]["resid_kin"][i], np.float32), \
                np.asarray(rz[e]["cell_kin"][i])

    bl = BL.load()
    keys = list(map(str, bl["keys"]))
    hz = [zarr.open(str(C.OUT_A / k / "align.zarr"), "r") for k in keys]
    heps = {}

    def hand_get(n, rng):
        for _ in range(n):
            e = rng.integers(len(keys))
            ok = np.flatnonzero(np.asarray(hz[e]["fit_final"][:]) >= C.MIN_FIT)
            i = int(rng.choice(ok))
            if e not in heps:
                ds, epn = keys[e].split("/")
                heps[e] = C.EpisodeData(ds, int(epn[2:5]))
            yield e, i, np.asarray(heps[e].u["camera/infrared_1/frames"][i, ::2, ::2]), \
                np.asarray(hz[e]["resid"][i], np.float32), np.asarray(hz[e]["cell"][i])

    res = {}
    res["robot_kinematic_raw"], o_r = collect(robot_get, 400, rng)
    res["robot_kinematic_minus_robot_baseline"], _ = collect(robot_get, 400, rng, Bm=blr["B_mold"])
    res["handheld_refined_raw"], o_h = collect(hand_get, 400, rng)
    res["handheld_refined_minus_baseline"], _ = collect(hand_get, 400, rng, Bm=bl["B_mold"])
    res["thresholds_ir"] = dict(bright=BRIGHT, dark=DARK)
    print(json.dumps(res, indent=1))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a_, (o, t) in zip(ax, ((o_r, "robot: kinematic pose, 1 calibration"), (o_h, "handheld: tag + per-frame refine"))):
        for k in ("metal", "ply"):
            v = np.concatenate(o[k])
            a_.hist(v, bins=np.linspace(-6, 8, 141), histtype="step", density=True, label=f"{k} (median {np.median(v):.2f} mm)")
        a_.axvline(0, color="k", lw=0.5)
        a_.set_title(t, fontsize=9)
        a_.set_xlabel("signed distance to bare-mold mesh (mm)")
        a_.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RC.OUT_R / "figures" / "metal_vs_ply.png", dpi=90)
    mp = RC.OUT_R / "metrics.json"
    m = json.load(open(mp))
    m["metal_vs_ply"] = res
    mp.write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
