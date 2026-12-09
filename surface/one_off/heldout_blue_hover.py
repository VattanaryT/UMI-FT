#!/usr/bin/env python3
"""Why blue episode 3 predicts a hover. New file. Does not overwrite the open loop.

δn < 0 is press. force_openloop._lifts sets positive when any pred[:, 2] > 0,
and expand_r4_action copies that column into the decoded action.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "surface"
sys.path[:0] = [
    str(SCRIPTS),
    str(ROOT / "PyriteML"),
    str(ROOT / "PyriteConfig"),
    str(ROOT / "PyriteUtility"),
    str(ROOT),
]

import surface.one_off.heldout_blue_openloop as blue  # noqa: E402
from surface.eval.export_openloop import load_policy, replan_rows  # noqa: E402
from surface.field.field_v2 import mold_frame  # noqa: E402
from surface.datasets.field_v2_dataset import mold_local  # noqa: E402
from surface.labels.fixb_labels import pose7_to_Rp, so3_to_rot6d_rows  # noqa: E402
from surface.field.fixb_smooth_field import SmoothFrameField  # noqa: E402
from surface.backends.hardware.mold_aware_runtime import expand_r4_action  # noqa: E402
from PyriteConfig.tasks.umift.umift_type_conversions import raw_to_obs_inference  # noqa: E402
from PyriteUtility.planning_control.mpc import ModelPredictiveController  # noqa: E402

TRAIN = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/"
    "r4vt_field_v2n_v3r_liftos/acp_replay_buffer.zarr"
)
EP9 = "episode_9"
OUT = blue.OUT / "hover_ep3.json"


def _sign_check() -> None:
    blue._sign_check()
    action = np.zeros((2, 10))
    action[:, 2] = [-0.004, 0.009]
    column = expand_r4_action(action)[:, 2]
    # force_openloop: a lift is any predicted column 2 above zero.
    if not np.allclose(column, action[:, 2]) or np.any(column[:1] > 0) or not np.any(column[1:] > 0):
        raise RuntimeError(column)


def _pct(values: np.ndarray) -> list:
    return np.round(np.percentile(np.asarray(values), [1, 50, 99], axis=0), 3).tolist()


def _outside(sample: np.ndarray, train: np.ndarray) -> float:
    sample = np.atleast_2d(sample)
    train = np.atleast_2d(train)
    lo, hi = train.min(0), train.max(0)
    return float(np.mean(np.any((sample < lo) | (sample > hi), axis=1)))


def _kappa(vertices: np.ndarray, normals: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    _, ix = cKDTree(vertices).query(vertices, k=9)
    nb = vertices[ix[:, 1:]]
    nn = normals[ix[:, 1:]]
    dist = np.linalg.norm(nb - vertices[:, None, :], axis=2).clip(1e-6, None)
    return np.mean(np.linalg.norm(nn - normals[:, None, :], axis=2) / dist, axis=1)


def _svd_long(vertices: np.ndarray) -> np.ndarray:
    origin = vertices.mean(0)
    _, _, vt = np.linalg.svd(vertices - origin, full_matrices=False)
    return vt[0]


def _low(group, frame: bool = False) -> dict:
    pose = np.asarray(group["ts_pose_fb_0"], dtype=np.float64)
    out = {
        "xyz": pose[:, :3],
        "sd": np.asarray(group["mold_signed_distance_0"], dtype=np.float64).reshape(-1),
        "normal": np.asarray(group["mold_normal_0"], dtype=np.float64),
        "rot6d": np.asarray(group["mold_R_field_rot6d_0"], dtype=np.float64),
        "curv": np.asarray(group["mold_curvature_0"], dtype=np.float64),
    }
    if frame:
        out["frame"] = np.asarray(group["mold_R_field_0"], dtype=np.float64).reshape(-1, 3, 3)
    return out


def _distributions(field, zroot, train, blue_origin, blue_axes, train_origin) -> dict:
    blue_rows = []
    for episode in range(6):
        src = blue._episode(zroot, episode)
        _R, xyz = pose7_to_Rp(src["pose"])
        q = field.query(xyz)
        blue_rows.append(
            {
                "sd": np.asarray(q["sd"]),
                "normal": np.asarray(q["n_out"]),
                "rot6d": so3_to_rot6d_rows(np.asarray(q["R"])),
                "pca": mold_local(xyz, blue_origin, blue_axes),
                "fed": xyz,
                "foot": np.asarray(q["x_s"]),
            }
        )
    got = {key: np.concatenate([row[key] for row in blue_rows]) for key in blue_rows[0]}
    train_sd, train_n, train_r, train_pca, train_side = [], [], [], [], []
    spec = train.attrs["field_v2_axes"]
    train_axes = np.asarray(spec["axes"], dtype=np.float64)
    for name in train["data"].keys():
        low = _low(train["data"][name])
        train_sd.append(low["sd"])
        train_n.append(low["normal"])
        train_r.append(low["rot6d"])
        train_pca.append(mold_local(low["xyz"], np.asarray(spec["origin"]), train_axes))
        train_side.append(np.sum((low["xyz"] - train_origin) * low["normal"], axis=1) < 0)
    ref = {
        "sd": np.concatenate(train_sd),
        "normal": np.concatenate(train_n),
        "rot6d": np.concatenate(train_r),
        "pca": np.concatenate(train_pca),
    }
    # ponytail: 4k normals. The cone test does not need every training row.
    pick = np.linspace(0, len(ref["normal"]) - 1, 4000).astype(int)
    blue_pick = np.linspace(0, len(got["normal"]) - 1, 4000).astype(int)
    dots = got["normal"][blue_pick] @ ref["normal"][pick].T
    concave = float(np.mean(np.sum((got["foot"] - blue_origin) * got["normal"], axis=1) < 0))
    return {
        "blue_sd_mm": _pct(got["sd"] * 1e3),
        "train_sd_mm": _pct(ref["sd"] * 1e3),
        "blue_sd_neg": round(float(np.mean(got["sd"] < 0)), 3),
        "train_sd_neg": round(float(np.mean(ref["sd"] < 0)), 3),
        "sd_outside": round(_outside(got["sd"][:, None], ref["sd"][:, None]), 3),
        "normal_outside": round(_outside(got["normal"], ref["normal"]), 3),
        "rot6d_outside": round(_outside(got["rot6d"], ref["rot6d"]), 3),
        "pca_outside": round(_outside(got["pca"], ref["pca"]), 3),
        "fed_outside_pca_range": round(_outside(got["fed"], ref["pca"]), 3),
        "blue_pca_mm": _pct(got["pca"] * 1e3),
        "train_pca_mm": _pct(ref["pca"] * 1e3),
        "blue_fed_mm": _pct(got["fed"] * 1e3),
        "normal_maxdot_p": [round(float(v), 3) for v in np.percentile(dots.max(1), [5, 50])],
        "concave_frac": round(concave, 3),
        "train_concave_frac": round(float(np.mean(np.concatenate(train_side))), 3),
        "n_blue": int(len(got["sd"])),
        "n_train": int(len(ref["sd"])),
    }


def _axes(field) -> dict:
    import zarr

    saved = np.asarray(json.loads((blue.OUT / "axes.json").read_text())["axes"], dtype=np.float64)
    spec = zarr.open(str(TRAIN), "r").attrs["field_v2_axes"]
    train_axes = np.asarray(spec["axes"], dtype=np.float64)
    frames = np.asarray(np.load(blue.FRAMES)["frames"], dtype=np.float64)
    raw = _svd_long(np.asarray(field.vertices))
    ep9 = zarr.open(str(TRAIN), "r")["data"][EP9]
    train_t1 = np.asarray(ep9["mold_R_field_0"]).reshape(-1, 3, 3)[:, :, 0]
    dots = [float(np.dot(saved[:, i], train_axes[:, i])) for i in range(3)]
    return {
        "axis_dot": [round(v, 3) for v in dots],
        "blue_t1_dot_long": round(float(np.mean(frames[:, :, 0] @ saved[:, 0])), 3),
        "train_t1_dot_long": round(float(np.mean(train_t1 @ train_axes[:, 0])), 3),
        "blue_long_flipped_by_base": bool(np.dot(saved[:, 0], raw) < 0),
        "angle_deg": [round(float(np.degrees(np.arccos(np.clip(v, -1, 1)))), 1) for v in dots],
    }


def _pack(src, xyz, geom, shape):
    raw = {
        "rgb_0": src["rgb"],
        "ts_pose_fb_0": src["pose"],
        "robot_time_stamps_0": src["robot_t"],
        "rgb_time_stamps_0": src["rgb_t"],
        "wrench_left_0": src["wrench"],
        "wrench_right_0": np.zeros_like(src["wrench"]),
        "wrench_time_stamps_0": src["wrench_t"],
        "mold_signed_distance_0": geom[:, :1].astype(np.float32),
        "mold_normal_0": geom[:, 1:4].astype(np.float32),
        "mold_R_field_rot6d_0": geom[:, 4:].astype(np.float32),
    }
    packed = {}
    raw_to_obs_inference(raw, packed, shape)
    packed["obs"]["robot0_eef_pos"] = xyz.astype(np.float32)
    return packed["obs"]


def _window(controller, obs, need, robot_i, robot_t, rgb_t, wrench_t):
    t = robot_t[robot_i - 1]
    rgb_i = int(np.searchsorted(rgb_t, t, side="right"))
    wrench_i = int(np.searchsorted(wrench_t, t, side="right"))
    ends, ok = {}, True
    for key in need:
        if "rgb" in key or "depth" in key:
            ends[key] = rgb_i
        elif "wrench" in key:
            ends[key] = wrench_i
        else:
            ends[key] = robot_i
        ok = ok and ends[key] >= need[key]
    if not ok:
        return None
    window = blue._tail(obs, ends)
    if "depth_0" in need and "depth_0" not in window:
        window["depth_0"] = np.zeros((ends["depth_0"], 224, 224, 3), dtype=np.float32)
    sampled = controller.sample_sparse_obs(window)
    policy_obs, _base = controller.preprocess_policy_obs(sampled)
    return policy_obs


def _forward(policy, device, policy_obs, seed: bool = True) -> np.ndarray:
    import torch

    if seed:
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed(0)
    batched = {
        "sparse": {
            key: torch.from_numpy(np.asarray(value))[None].to(device)
            for key, value in policy_obs.items()
        }
    }
    with torch.no_grad():
        result = policy.predict_action(batched)
    action = result["sparse"][0].detach().cpu().numpy() if result.get("sparse") is not None else result["action"][0].detach().cpu().numpy()
    return np.asarray(action, dtype=np.float64)


def _swap(field) -> dict:
    import zarr
    from omegaconf import OmegaConf

    from surface.policy.drop_depth_inputs import apply_drop_depth_inputs

    zroot = zarr.open(str(blue.ACP), "r")["data"]
    src = blue._episode(zroot, 3)
    R_tool, xyz = pose7_to_Rp(src["pose"])
    queried, fn, _force = blue._forces(R_tool, xyz, src["wrench"], src["wrench_t"], src["robot_t"], field)
    geom = np.concatenate(
        [
            np.asarray(queried["sd"])[:, None],
            np.asarray(queried["n_out"]),
            so3_to_rot6d_rows(np.asarray(queried["R"])),
        ],
        axis=1,
    )
    _x, vid, _w = field.closest(xyz)
    kappa = _kappa(np.asarray(field.vertices), np.asarray(field.normals))
    blue_k = kappa[vid[:, 0]]
    policy, cfg, _stock, device = load_policy(blue.CKPT["liftos"], "cuda")
    apply_drop_depth_inputs(cfg)
    shape = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
    need = {
        key: (int(attr["horizon"]) - 1) * int(attr["down_sample_steps"]) + 1
        for key, attr in shape["sample"]["obs"]["sparse"].items()
    }
    controller = ModelPredictiveController(
        shape, shape["id_list"], policy, lambda _a: (lambda _t: None), execution_horizon=6
    )
    obs = _pack(src, xyz, geom, shape)
    train = zarr.open(str(TRAIN), "r")["data"][EP9]
    low = _low(train)
    spec = zarr.open(str(TRAIN), "r").attrs["field_v2_axes"]
    ep9_xyz = mold_local(low["xyz"], np.asarray(spec["origin"]), np.asarray(spec["axes"]))
    ep9_geom = np.concatenate([low["sd"][:, None], low["normal"], low["rot6d"]], axis=1)
    ep9_src = {
        "rgb": train["rgb_0"],
        "pose": np.asarray(train["ts_pose_fb_0"]),
        "robot_t": np.asarray(train["robot_time_stamps_0"]).reshape(-1),
        "rgb_t": np.asarray(train["rgb_time_stamps_0"]).reshape(-1),
        "wrench": np.asarray(train["wrench_left_0"]),
        "wrench_t": np.asarray(train["wrench_time_stamps_0"]).reshape(-1),
    }
    ep9_obs = _pack(ep9_src, ep9_xyz, ep9_geom, shape)
    ep9_k = np.linalg.norm(low["curv"][:, :2], axis=1)
    ids = list(range(len(src["rgb_t"])))
    queries = []
    for index, _gap in replan_rows(ids, 6):
        robot_i = int(np.searchsorted(src["robot_t"], src["rgb_t"][index], side="right"))
        if robot_i < need["robot0_eef_pos"] or abs(float(fn[robot_i - 1])) < 5.0:
            continue
        queries.append(robot_i)
    if len(queries) > 48:
        queries = [queries[i] for i in np.linspace(0, len(queries) - 1, 48).astype(int)]
    valid = np.arange(need["robot0_eef_pos"], len(ep9_k))
    print(f"[swap] {len(queries)} contact windows", flush=True)
    names = {
        "mold_geom": "robot0_mold_geom",
        "eef_pos": "robot0_eef_pos",
        "rgb": "rgb_0",
        "wrench": "robot0_eef_wrench_left",
    }
    got = {name: [] for name in ["baseline", *names]}
    angles = []
    for n_done, robot_i in enumerate(queries):
        base = _window(controller, obs, need, robot_i, src["robot_t"], src["rgb_t"], src["wrench_t"])
        if base is None:
            continue
        normal = np.asarray(queried["n_out"][robot_i - 1])
        ang = np.arccos(np.clip(low["normal"][valid] @ normal, -1, 1))
        dist = ang + 0.02 * np.abs(ep9_k[valid] - blue_k[robot_i - 1])
        match = int(valid[int(np.argmin(dist))])
        angles.append(float(np.degrees(ang[int(np.argmin(dist))])))
        other = _window(
            controller, ep9_obs, need, match + 1, ep9_src["robot_t"], ep9_src["rgb_t"], ep9_src["wrench_t"]
        )
        if other is None:
            continue
        got["baseline"].append(_forward(policy, device, base)[0])
        for name, key in names.items():
            mixed = dict(base)
            mixed[key] = other[key]
            got[name].append(_forward(policy, device, mixed)[0])
        if n_done % 12 == 0:
            print(f"[swap] {n_done}", flush=True)
    rows = {}
    base_dn = np.array([a[2] for a in got["baseline"]]) * 1e3
    base_v2 = np.array([a[1] for a in got["baseline"]]) * 1e3
    for name, actions in got.items():
        dn = np.array([a[2] for a in actions]) * 1e3
        v2 = np.array([a[1] for a in actions]) * 1e3
        rows[name] = {
            "dn_mm": round(float(np.median(dn)), 2),
            "v2_mm_s": round(float(np.median(v2)), 1),
            "d_dn_mm": round(float(np.median(dn - base_dn)), 2),
            "d_v2_mm_s": round(float(np.median(v2 - base_v2)), 1),
        }
    order = sorted((abs(rows[name]["d_dn_mm"]), name) for name in names)
    from surface.backends.hardware.mold_aware_runtime import FixBActionEnsembler

    chain = []
    for index, _gap in replan_rows(ids, 6):
        robot_i = int(np.searchsorted(src["robot_t"], src["rgb_t"][index], side="right"))
        if robot_i >= need["robot0_eef_pos"]:
            chain.append(robot_i)
    chain = chain[:24]
    prepared = []
    for robot_i in chain:
        base = _window(controller, obs, need, robot_i, src["robot_t"], src["rgb_t"], src["wrench_t"])
        normal = np.asarray(queried["n_out"][robot_i - 1])
        ang = np.arccos(np.clip(low["normal"][valid] @ normal, -1, 1))
        dist = ang + 0.02 * np.abs(ep9_k[valid] - blue_k[robot_i - 1])
        match = int(valid[int(np.argmin(dist))])
        other = _window(
            controller, ep9_obs, need, match + 1, ep9_src["robot_t"], ep9_src["rgb_t"], ep9_src["wrench_t"]
        )
        prepared.append((base, other))

    def _blended(pick):
        ens = FixBActionEnsembler(decay_m=0.01)
        dn, v2, raw0 = [], [], []
        for n, (base, other) in enumerate(prepared):
            if base is None or other is None:
                continue
            used = dict(base)
            if pick:
                used[names[pick]] = other[names[pick]]
            action = _forward(policy, device, used, seed=False)
            ens.push(n * 6, action)
            blended = ens.pop(6)
            dn.append(blended[:, 2])
            v2.append(blended[:, 1])
            raw0.append(float(action[0, 2]))
        return {
            "blend_dn_mm": round(float(np.median(np.concatenate(dn)) * 1e3), 1),
            "blend_v2_mm_s": round(float(np.median(np.concatenate(v2)) * 1e3), 1),
            "step0_dn_mm": round(float(np.median(raw0) * 1e3), 1),
        }

    print("[chain] 24 replans", flush=True)
    chained = {"baseline": _blended(None)}
    for name in names:
        chained[name] = _blended(name)
        print(f"[chain] {name}", chained[name], flush=True)
    return {
        "n": len(got["baseline"]),
        "match_angle_deg": round(float(np.median(angles)), 1),
        "rows": rows,
        "step0_driver": order[-1][1],
        "driver": max(names, key=lambda name: abs(chained[name]["blend_dn_mm"] - chained["baseline"]["blend_dn_mm"])),
        "rgb_matters": abs(chained["rgb"]["blend_dn_mm"] - chained["baseline"]["blend_dn_mm"]) >= 5.0,
        "chain": chained,
    }


def main() -> None:
    import zarr

    _sign_check()
    if _outside(np.array([[0.0, 5.0]]), np.array([[0.0, 0.0], [1.0, 1.0]])) != 1.0:
        raise RuntimeError("outside")
    field = SmoothFrameField(blue.FIELD, blue.FRAMES)
    zroot = zarr.open(str(blue.ACP), "r")["data"]
    train = zarr.open(str(TRAIN), "r")
    spec = train.attrs["field_v2_axes"]
    # Blue positions use the blue mold axes. The training axes are a different fixture.
    origin, axes = mold_frame(np.asarray(field.vertices), np.zeros(len(field.vertices), dtype=bool))
    dist = _distributions(field, zroot, train, origin, axes, np.asarray(spec["origin"]))
    axes_row = _axes(field)
    print("[dist]", json.dumps(dist), flush=True)
    print("[axes]", json.dumps(axes_row), flush=True)
    swap = _swap(field)
    print("[swap]", json.dumps(swap), flush=True)
    OUT.write_text(json.dumps({"sign": "dn<0 press", "dist": dist, "axes": axes_row, "swap": swap}, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
