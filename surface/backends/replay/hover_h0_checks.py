"""Why pe_guard h0-h3 commands clearance. No robot.

1. Policy on the train-frame hardware obs with the ep9 wrench window, and the
   reverse. 2. Hardware history versus the ep9 training window, then h0 with
   that window. 3. Wrench frame and F·n.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import zarr

os.environ.setdefault("UMIFT_MOLD_LOCAL_POS", "1")
os.environ.setdefault(
    "UMIFT_MOLD_LOCAL_ZARR",
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/"
    "r4vt_field_v2n_v3r_liftos/acp_replay_buffer.zarr",
)

from PyriteConfig.tasks.umift.umift_type_conversions import sparse_obs_to_obs_sample
from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
from PyriteUtility.pytorch_utils.model_io import load_policy
from PyriteUtility.spatial_math import spatial_utilities as su
from einops import rearrange
from surface.labels.fixb_labels import pose7_to_Rp
from surface.backends.hardware.mold_aware_runtime import apply_mold_local_pos

ROLLOUT = Path("/mnt/data/umidata/ft/vtevy/rollouts/2026-11-24_liftos_hw_pe_guard")
REPLAY = Path(__file__).resolve().parent / "out" / "replay_guard_train_frame"
ZARR = Path(os.environ["UMIFT_MOLD_LOCAL_ZARR"])
CKPT = Path(
    "/mnt/data/umidata/ft/training_outputs/"
    "oct_v35_h4s_r4vt_field_v2n_v3r_liftos/latest.ckpt"
)
# Hardware clock, slow_down 2, from the earlier pe_guard alignment.
QUERY = {0: 1220, 1: 1313, 2: 1380, 3: 1447}


def _window(times, values, query_time, horizon, stride):
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    query = int(np.searchsorted(times, query_time))
    query = min(max(query, 0), len(times) - 1)
    valid = min(int(horizon), query // int(stride) + 1)
    start = query - (valid - 1) * int(stride)
    out = np.asarray(values[start : query + 1 : int(stride)])
    if len(out) < horizon:
        pad = np.repeat(out[:1], horizon - len(out), axis=0)
        out = np.concatenate([pad, out], axis=0)
    return out, valid < horizon


def _demo_obs(ep, shape_meta, robot_index):
    times = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    query_time = float(times[robot_index])
    sparse = shape_meta["sample"]["obs"]["sparse"]
    pose = _window(
        times,
        np.asarray(ep["ts_pose_fb_0"]),
        query_time,
        sparse["robot0_eef_pos"]["horizon"],
        sparse["robot0_eef_pos"]["down_sample_steps"],
    )[0]
    pose9 = su.SE3_to_pose9(su.pose7_to_SE3(pose))
    rgb_t = np.asarray(ep["rgb_time_stamps_0"]).reshape(-1)
    rgb, _ = _window(
        rgb_t,
        ep["rgb_0"],
        query_time,
        sparse["rgb_0"]["horizon"],
        sparse["rgb_0"]["down_sample_steps"],
    )
    if rgb.ndim == 4 and rgb.shape[-1] not in (1, 3):
        rgb = np.moveaxis(rgb, 1, -1)
    wrench_t = np.asarray(ep["wrench_time_stamps_0"]).reshape(-1)
    wrench, _ = _window(
        wrench_t,
        np.asarray(ep["wrench_left_0"]),
        query_time,
        sparse["robot0_eef_wrench_left"]["horizon"],
        sparse["robot0_eef_wrench_left"]["down_sample_steps"],
    )
    geom_h = sparse["robot0_mold_geom"]["horizon"]
    geom_ds = sparse["robot0_mold_geom"]["down_sample_steps"]
    signed, _ = _window(
        times, np.asarray(ep["mold_signed_distance_0"]).reshape(-1, 1), query_time, geom_h, geom_ds
    )
    normal, _ = _window(
        times, np.asarray(ep["mold_normal_0"]).reshape(-1, 3), query_time, geom_h, geom_ds
    )
    rot6, _ = _window(
        times, np.asarray(ep["mold_R_field_rot6d_0"]).reshape(-1, 6), query_time, geom_h, geom_ds
    )
    raw = {
        "rgb_0": rgb,
        "robot0_eef_pos": pose9[:, :3],
        "robot0_eef_rot_axis_angle": pose9[:, 3:],
        "robot0_eef_wrench_left": wrench,
        "robot0_eef_wrench_right": np.zeros_like(wrench),
        "robot0_mold_geom": np.concatenate(
            [signed, normal, rot6], axis=-1
        ).astype(np.float32),
    }
    processed, _ = sparse_obs_to_obs_sample(
        obs_sparse=raw,
        shape_meta=shape_meta,
        reshape_mode="reshape",
        id_list=[0],
        ignore_rgb=False,
        SE3_fixture_from_world=None,
    )
    return apply_mold_local_pos(processed)


def _predict(policy, obs, device):
    batched = {
        "sparse": {
            key: rearrange(np.asarray(value), "... -> 1 ...")
            for key, value in obs.items()
            if key in (
                "rgb_0",
                "robot0_eef_pos",
                "robot0_eef_rot_axis_angle",
                "robot0_eef_wrench_left",
                "robot0_eef_wrench_right",
                "robot0_mold_geom",
            )
        }
    }
    tensor = {
        "sparse": {
            key: torch.from_numpy(np.asarray(value)).to(device)
            for key, value in batched["sparse"].items()
        }
    }
    with torch.no_grad():
        result = policy.predict_action(tensor)
    raw = result["sparse"][0] if "sparse" in result else result["action"][0]
    return raw.detach().to("cpu").numpy()


def _steps(action):
    action = np.asarray(action)
    if action.shape[-1] == 27:
        v2 = action[:6, 1]
        dn = action[:6, 2]
    else:
        v2 = action[:6, 1]
        dn = action[:6, 2]
    return v2, dn


def _fn(force_tcp, rotation, normal):
    force = rotation @ np.asarray(force_tcp, dtype=np.float64).reshape(3)
    normal = np.asarray(normal, dtype=np.float64).reshape(3)
    normal = normal / np.linalg.norm(normal)
    return float(force @ normal)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, shape_meta = load_policy(str(CKPT), device)
    ep = zarr.open_group(str(ZARR), mode="r")["data"]["episode_9"]
    hardware = zarr.open_group(str(ROLLOUT), mode="r")
    replay = zarr.open_group(str(REPLAY), mode="r")
    robot_t = np.asarray(ep["robot_time_stamps_0"]).reshape(-1)
    demo_v = np.asarray(ep["fixb_v_par_0"])
    demo_dn = np.asarray(ep["fixb_delta_n_0"]).reshape(-1)
    field = np.asarray(ep["mold_R_field_0"]).reshape(-1, 3, 3)
    pose = np.asarray(ep["ts_pose_fb_0"])
    wrench = np.asarray(ep["wrench_left_0"])
    wrench_t = np.asarray(ep["wrench_time_stamps_0"]).reshape(-1)

    print("\n== 2. startup history ==")
    print(
        "The runner holds the start pose for POLICY_LOOKBACK_S = 8 s "
        "(policy_start_pose.py:29, umift_env_runner.py:2665) so the lookback "
        "is that pose. Lead-in is 0 unless UMIFT_LEAD_IN_S is set. "
        "The sampler repeats the first frame only when the query is near "
        "episode start (sampler_umift.py:1090). idx 1220 is not."
    )
    for horizon, index in ((0, 1220), (1, 1313)):
        logged = replay[f"horizon_{horizon}"]["obs_policy"]
        demo = _demo_obs(ep, shape_meta, index)
        print(f"\nh{horizon} ep9 idx {index}")
        for key in (
            "robot0_eef_pos",
            "robot0_eef_rot_axis_angle",
            "robot0_eef_wrench_left",
            "robot0_mold_geom",
            "rgb_0",
        ):
            hw = np.asarray(logged[key])
            tr = np.asarray(demo[key])
            if hw.shape != tr.shape:
                print(f"  {key} shape hw {hw.shape} train {tr.shape}")
                continue
            diff = np.abs(hw.astype(np.float64) - tr.astype(np.float64))
            per = diff.reshape(diff.shape[0], -1).max(axis=1)
            print(
                f"  {key} max|diff| by step "
                f"first {per[0]:.4g} mid {per[len(per)//2]:.4g} last {per[-1]:.4g} "
                f"peak {per.max():.4g}"
            )
        pos = np.asarray(logged["robot0_eef_pos"])
        dpos = np.asarray(demo["robot0_eef_pos"])
        print(
            f"  pos span mm hw {np.linalg.norm(pos[-1]-pos[0])*1e3:.2f} "
            f"train {np.linalg.norm(dpos[-1]-dpos[0])*1e3:.1f}"
        )
        wr = np.asarray(logged["robot0_eef_wrench_left"])
        dw = np.asarray(demo["robot0_eef_wrench_left"])
        print(
            f"  |F| N hw last {np.linalg.norm(wr[-1,:3]):.2f} "
            f"max {np.linalg.norm(wr[:,:3], axis=1).max():.2f} | "
            f"train last {np.linalg.norm(dw[-1,:3]):.2f} "
            f"max {np.linalg.norm(dw[:,:3], axis=1).max():.2f}"
        )

    print("\n== 1 and 2b. policy v2 / δn, first 6 steps ==")
    print(
        "case                         step  v2_cmd   v2_lbl    dn_mm   dn_lbl"
    )
    labels = {}
    for horizon, index in QUERY.items():
        t0 = float(robot_t[index])
        labels[horizon] = []
        for step in range(6):
            j = int(np.argmin(np.abs(robot_t - (t0 + step / 15.0))))
            labels[horizon].append((float(demo_v[j, 1]), float(demo_dn[j])))
        hw_action = hardware[f"horizon_{horizon}"]["action"]
        hv = np.asarray(hw_action["v_par"])[:6, 1]
        hd = np.asarray(hw_action["delta_n"]).reshape(-1)[:6]
        base = replay[f"horizon_{horizon}"]["obs_policy"]
        demo = _demo_obs(ep, shape_meta, index)
        swapped = {key: np.asarray(base[key]) for key in base.keys()}
        swapped["robot0_eef_wrench_left"] = np.asarray(demo["robot0_eef_wrench_left"])
        swapped["robot0_eef_wrench_right"] = np.asarray(demo["robot0_eef_wrench_right"])
        reverse = {key: np.asarray(demo[key]) for key in demo.keys()}
        reverse["robot0_eef_wrench_left"] = np.asarray(base["robot0_eef_wrench_left"])
        reverse["robot0_eef_wrench_right"] = np.asarray(base["robot0_eef_wrench_right"])
        cases = {
            "hardware log": (hv, hd),
            "demo wrench": _steps(_predict(policy, swapped, device)),
            "demo obs, hw wrench": _steps(_predict(policy, reverse, device)),
        }
        if horizon == 0:
            cases["ep9 history"] = _steps(_predict(policy, demo, device))
        for name, (v2, dn) in cases.items():
            for step in range(6):
                lv, ld = labels[horizon][step]
                print(
                    f"h{horizon} {name:24s} {step}  {v2[step]:+7.3f}  {lv:+7.3f}  "
                    f"{dn[step]*1e3:+6.1f}  {ld*1e3:+6.1f}"
                )

    print("\n== 3. wrench frame and sign ==")
    T = load_workcell_extrinsics().T_fixture_from_right_base
    print(
        "Both runners leave the wrench unchanged: SE3_i_base is the last "
        "relative pose, which is identity "
        "(umift_type_conversions.py sparse path, surface_frames 736 and "
        "standard_bc 694). Axis order is Fx Fy Fz Tx Ty Tz."
    )
    print(
        "Training: FT300 raw -> R_STD_FT and the 0.16 m lever "
        "(frame_conventions.py:209), published in frame tcp "
        "(ft_sensor_ros_publisher.py:142). The liftos zarr says "
        "wrench_source tcp_from_publisher_v2, pose_and_wrench_body_frame tcp."
    )
    print(
        "Hardware: getActualTCPForce is base-frame, then Adj^T into the tool "
        "and the unloaded offset is subtracted "
        "(ur_rtde.cpp:178 getWrenchTool, :424 getWrenchToolCalibrated). "
        "FORCE_MODE_UR serves that buffer "
        "(manip_server.cc:674). The python runner does not rotate it again."
    )
    print("idx    demo Fn  demo |F|  demo |tau|  hw Fn   hw |F|  hw |tau|")
    for horizon, index in QUERY.items():
        j = int(np.argmin(np.abs(wrench_t - robot_t[index])))
        rotation, _ = pose7_to_Rp(pose[index : index + 1])
        normal = -field[index, :, 2]
        demo_fn = _fn(wrench[j, :3], rotation[0], normal)
        action = hardware[f"horizon_{horizon}"]["action"]
        hw = np.asarray(action["wrench"])
        vt = np.asarray(action["ts_virtual_targets_0"][0])
        tool, _ = pose7_to_Rp(vt.reshape(1, 7))
        tool_fix = T[:3, :3] @ tool[0]
        geom = np.asarray(hardware[f"horizon_{horizon}"]["obs_policy"]["robot0_mold_geom"][-1])
        hw_fn = _fn(hw[:3], tool_fix, geom[1:4])
        print(
            f"{index:5d}  {demo_fn:+7.2f}  {np.linalg.norm(wrench[j,:3]):7.2f}  "
            f"{np.linalg.norm(wrench[j,3:]):7.2f}   {hw_fn:+7.2f}  "
            f"{np.linalg.norm(hw[:3]):6.2f}  {np.linalg.norm(hw[3:]):6.2f}"
        )
    # A clearly pressed demo sample and the hardware peak.
    force = np.linalg.norm(wrench[:, :3], axis=1)
    j = int(np.argmax(force))
    i = int(np.argmin(np.abs(robot_t - wrench_t[j])))
    rotation, _ = pose7_to_Rp(pose[i : i + 1])
    demo_fn = _fn(wrench[j, :3], rotation[0], -field[i, :, 2])
    print(
        f"demo peak |F| {force[j]:.1f} N at robot {i}, "
        f"F·n_out {demo_fn:+.1f} N, |tau| {np.linalg.norm(wrench[j,3:]):.2f} Nm, "
        f"δn {demo_dn[i]*1e3:+.1f} mm"
    )
    peak = None
    for horizon in range(105):
        hw = np.asarray(hardware[f"horizon_{horizon}"]["action"]["wrench"])
        mag = float(np.linalg.norm(hw[:3]))
        if peak is None or mag > peak[0]:
            peak = (mag, horizon, hw)
    mag, horizon, hw = peak
    vt = np.asarray(hardware[f"horizon_{horizon}"]["action"]["ts_virtual_targets_0"][0])
    tool, _ = pose7_to_Rp(vt.reshape(1, 7))
    geom = np.asarray(hardware[f"horizon_{horizon}"]["obs_policy"]["robot0_mold_geom"][-1])
    hw_fn = _fn(hw[:3], T[:3, :3] @ tool[0], geom[1:4])
    print(
        f"hw peak |F| {mag:.1f} N at h{horizon}, F·n_geom {hw_fn:+.1f} N, "
        f"|tau| {np.linalg.norm(hw[3:]):.2f} Nm"
    )


if __name__ == "__main__":
    main()
