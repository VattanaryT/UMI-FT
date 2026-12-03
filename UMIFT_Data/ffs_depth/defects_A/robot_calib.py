#!/usr/bin/env python3
"""Approach A on robot rollouts, step 1: ONE hand-eye (T_tcp_cam) + ONE fixture correction (F),
shared by all episodes, from robust point-to-plane alignment of many frames to the mold.

    p_fixture = F @ T_fixture_from_right_base @ T_base_tcp(t) @ X @ p_cam,   X = T_tcp_cam

Steps
  1. initial-guess check: the wand mount (frame_conventions.default_T_tcp_d405) and variants
     (180 deg about TCP z, quaternion order xyzw) scored by the share of on-mold points within
     2 mm / 10 mm over sampled frames (pure kinematics, no correction);
  2. joint Gauss-Newton over sampled frames of all episodes (annealed Tukey, damped), from the
     best guess after a hand-eye-only refine of each guess;
  3. the same per episode (consistency), and a capture-time offset scan with the global result.
Writes A_robot/calib.json.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot

import core as C
import robot_common as RC


def se3(rv, t):
    T = np.eye(4)
    T[:3, :3] = Rot.from_rotvec(rv).as_matrix()
    T[:3, 3] = t
    return T


def describe(T):
    return dict(t_mm=(T[:3, 3] * 1000).round(2).tolist(),
                rotvec_deg=np.degrees(Rot.from_matrix(T[:3, :3]).as_rotvec()).round(3).tolist(),
                angle_deg=round(C.rot_deg(T), 3))


def sample_frames(eps, every, npts, rng, dt=0.0):
    """[(episode index, A_i = T_fixture_tcp, camera points (n,3))]"""
    Tfb = RC.T_fixture_from_right_base()
    out = []
    for k, ep in enumerate(eps):
        for i in range(0, ep.T, every):
            P, _ = ep.cloud_cam(ep.depth(i))
            if len(P) < 2000:
                continue
            P = P[rng.choice(len(P), min(npts, len(P)), replace=False)]
            out.append((k, Tfb @ ep.T_base_tcp(ep.server_t[i] + dt), P))
    return out


def score(mold, frames, X, F=np.eye(4)):
    """per-frame share of points (all, not only on-mold) within 2 mm, and on-mold fit fraction."""
    f2, fit, med = [], [], []
    for _, A, P in frames:
        sd, _, _, apr = mold.closest(C.xf(P, F @ A @ X))
        ok = ~apr
        f2.append(np.mean((np.abs(sd) < 0.002) & ok))
        on = (np.abs(sd) < 0.015) & ok
        fit.append(np.mean(np.abs(sd[on]) < 0.002) if on.sum() > 50 else 0.0)
        med.append(np.median(np.abs(sd[on])) * 1000 if on.sum() > 50 else np.nan)
    return dict(frac2mm=float(np.median(f2)), fit=float(np.median(fit)),
                conv=float(np.mean(np.array(fit) >= C.MIN_FIT)), med_abs_mm=float(np.nanmedian(med)))


def joint_fit(mold, frames, X, F, scales=(30.0, 20.0, 10.0, 6.0, 4.0, 3.0), iters=4, damping=1e-3,
              fit_F=True, fit_X=True):
    """Gauss-Newton on 12 (or 6) parameters; Tukey weights; correspondences re-found each iteration."""
    allc = np.concatenate([C.xf(P, F @ A @ X) for _, A, P in frames]).mean(0)
    for sc in scales:
        cs = sc / 1000
        for _ in range(iters):
            JtJ = np.zeros((12, 12))
            Jtr = np.zeros(12)
            n_in = 0
            for _, A, P in frames:
                M = F @ A @ X
                p = C.xf(P, M)
                sd, cp, n, apr = mold.closest(p)
                r = ((p - cp) * n).sum(1)
                u = r / cs
                m = (np.abs(u) < 1) & ~apr
                if m.sum() < 30:
                    continue
                n_in += int(m.sum())
                w = (1 - u[m] ** 2) ** 2
                pm, nm, rm = p[m], n[m], r[m]
                Jf = np.hstack([np.cross(pm - allc, nm), nm])  # F: left perturbation about centroid
                nc = nm @ M[:3, :3]  # n expressed in camera frame (R_M^T n)
                Jx = np.hstack([np.cross(P[m], nc), nc])  # X: right perturbation in camera frame
                J = np.hstack([Jf if fit_F else 0 * Jf, Jx if fit_X else 0 * Jx])
                JtJ += (J * w[:, None]).T @ J
                Jtr += (J * w[:, None]).T @ rm
            lam = damping * np.trace(JtJ) / 12 + 1e-12
            idx = [k for k in range(12) if (k < 6 and fit_F) or (k >= 6 and fit_X)]
            A_ = JtJ[np.ix_(idx, idx)] + lam * np.eye(len(idx))
            x = np.zeros(12)
            x[idx] = -np.linalg.solve(A_, Jtr[idx])
            if fit_F:
                F = C.se3_step(x[:6], allc) @ F
            if fit_X:
                X = X @ C.se3_step(x[6:], np.zeros(3))
            if np.linalg.norm(x) < 1e-7:
                break
    return X, F, n_in


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--npts", type=int, default=1500)
    p.add_argument("--dt", type=float, default=0.0, help="capture-time offset (s) added to camera server times")
    a = p.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    mold = C.RobustMold(C.fe.DEFAULT_MOLD)
    eps = [RC.RobotEpisode(n).load_disp() for n in RC.EPISODES]
    frames = sample_frames(eps, a.every, a.npts, rng, dt=a.dt)
    print(f"[calib] {len(frames)} frames sampled", flush=True)
    X0 = C.fe.T_tcp_cam()
    Rz = se3([0, 0, np.pi], [0, 0, 0])
    guesses = {"wand_mount": X0, "wand_mount_rotZ180_tcp": Rz @ X0}
    res = dict(n_frames=len(frames), every=a.every, dt_fit=a.dt, guesses={})
    for k, X in guesses.items():
        res["guesses"][k] = score(mold, frames, X)
        print("[calib] guess", k, res["guesses"][k], flush=True)
    # Raw guess scores are all poor (the robot mount is ~2 cm from the wand mount), so each guess is
    # refined (hand-eye only, then hand-eye + fixture) and the best refined result is kept. A coarse
    # rotation grid about the TCP origin was tried first and fell into a wrong basin (162 deg off).
    fits = {}
    for k, Xg in guesses.items():
        Xh, _, _ = joint_fit(mold, frames[::2], Xg, np.eye(4), fit_F=False)
        fits[k] = (score(mold, frames[::2], Xh), Xh)
        res["guesses"][k]["after_handeye_refine"] = fits[k][0]
        print("[calib] refined guess", k, fits[k][0], flush=True)
    best = max(fits, key=lambda k: fits[k][0]["fit"])
    X = fits[best][1]
    res["start"] = best
    # joint fit, all episodes
    X_g, F_g, n_in = joint_fit(mold, frames, X, np.eye(4))
    res["global"] = dict(X_tcp_cam=X_g.tolist(), F_fixture=F_g.tolist(), X_minus_wand=describe(np.linalg.inv(X0) @ X_g),
                         X=describe(X_g), F=describe(F_g), inliers=n_in,
                         score_wand_mount=res["guesses"]["wand_mount"], score_before=score(mold, frames, guesses[best]),
                         score_after=score(mold, frames, X_g, F_g))
    print("[calib] global", json.dumps({k: v for k, v in res["global"].items() if k not in ("X_tcp_cam", "F_fixture")}),
          flush=True)
    # hand-eye only (F = I) for comparison
    X_h, _, _ = joint_fit(mold, frames, guesses[best], np.eye(4), fit_F=False)
    res["handeye_only"] = dict(X=describe(X_h), X_minus_wand=describe(np.linalg.inv(X0) @ X_h),
                               score=score(mold, frames, X_h))
    print("[calib] handeye-only", json.dumps(res["handeye_only"]), flush=True)
    # per-episode
    res["per_episode"] = {}
    cams = []
    for k, ep in enumerate(eps):
        fr = [f for f in frames if f[0] == k]
        Xe, Fe, _ = joint_fit(mold, fr, X_g, F_g)
        # effect on camera pose vs global, at this episode's frames: camera-centre shift + rotation
        d_t, d_r = [], []
        for _, A, _ in fr:
            Tg, Te = F_g @ A @ X_g, Fe @ A @ Xe
            D = np.linalg.inv(Tg) @ Te
            d_t.append(np.linalg.norm(D[:3, 3]) * 1000)
            d_r.append(C.rot_deg(D))
        res["per_episode"][RC.short_name(ep.name)] = dict(
            n_frames=len(fr), X_vs_global=describe(np.linalg.inv(X_g) @ Xe), F_vs_global=describe(Fe @ np.linalg.inv(F_g)),
            camera_pose_vs_global_mm=float(np.median(d_t)), camera_pose_vs_global_deg=float(np.median(d_r)),
            score_global=score(mold, fr, X_g, F_g), score_own=score(mold, fr, Xe, Fe))
        print("[calib] episode", RC.short_name(ep.name), json.dumps(res["per_episode"][RC.short_name(ep.name)]), flush=True)
    # capture-time offset scan (global calibration)
    res["dt_scan"] = {}
    for dt in (-0.08, -0.04, -0.03, -0.025, -0.02, -0.015, -0.01, 0.0, 0.02, 0.04, 0.08):
        fr = sample_frames(eps, a.every * 2, 1000, np.random.default_rng(1), dt=dt)
        res["dt_scan"][str(dt)] = score(mold, fr, X_g, F_g)
        print("[calib] dt", dt, res["dt_scan"][str(dt)], flush=True)
    best_dt = max(res["dt_scan"], key=lambda k: res["dt_scan"][k]["fit"])
    res["dt_best_scan"] = float(best_dt)
    res["dt_used"] = a.dt  # the offset the calibration was fitted with; applied by robot_align.py
    res["seconds"] = time.time() - t0
    RC.OUT_R.mkdir(parents=True, exist_ok=True)
    (RC.OUT_R / "calib.json").write_text(json.dumps(res, indent=2))
    print("[calib] saved", RC.OUT_R / "calib.json", flush=True)


if __name__ == "__main__":
    main()
