import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import dill
import yaml
import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr
from scipy.spatial.transform import Rotation

# Fix B / mold-aware runtime (shared with offline eval scripts)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# from PyriteConfig.tasks.common.common_type_conversions import raw_to_obs
from PyriteConfig.tasks.umift.umift_type_conversions import raw_to_obs_inference
from PyriteConfig.tasks.umift.workcell_frames import (
    load_workcell_extrinsics,
    pose_frames_cfg,
    scan_crop_cfg,
    shape_meta_needs_fixture_frame,
)
from PyriteUtility.common import GracefulKiller
from PyriteUtility.planning_control.mpc import ModelPredictiveController
from PyriteUtility.planning_control.policy_clock import (
    PolicyElapsedClock,
    scale_obs_windows_by_slow_down,
)
from surface.backends.hardware.policy_start_pose import (
    POLICY_LOOKBACK_S,
    MAX_ROT_STEP_DEG,
    allow_normal_gap,
    arrival_error,
    descent_alpha_at_surface,
    position_accepted,
    position_parts,
    movej_path,
    plan_wrist_unwind,
    pose7_to_ur_rotvec,
    pose_rotation_deg,
    query_wrist_ik,
    demo_lookback_enabled,
    demo_lookback_poses,
    frame_pose7,
    read_policy_start_episode,
    read_policy_start_index,
    rotation_capped_waypoints,
    wrist3_seeds,
    zarr_for_policy_start,
)
from surface.backends.hardware.dataset_start_pose import (
    DATASET_START_EPISODE,
    central_episode_start,
    dataset_poses_are_fixture,
    dataset_zarr_for_option_d,
    pose7_change_frame,
    read_cartesian_safe_zone,
    tcp_inside_safe_zone,
)
from surface.backends.hardware.rollout_experiment_log import (
    CAMERA_HZ,
    append_rollout_journal,
    format_horizon_banner,
)
from surface.backends.hardware.stiffness_floor import (
    read_press_stiffness_floor,
    write_stiffness_trace,
)
from PyriteUtility.planning_control.scan_encoder_monitor import (
    ScanEncoderMonitor,
    render_scan_panel,
    stack_for_display,
)
from PyriteUtility.planning_control.temporal_ensemble import (
    DEFAULT_EXECUTION_HORIZON,
    DEFAULT_RAISE_EXEC_64_TO_32,
    blend_pose_chunk,
    make_pose_ensembler,
    resolve_execution_horizon,
)
from PyriteUtility.plotting.matplotlib_helpers import set_axes_equal
from PyriteUtility.pytorch_utils.model_io import load_policy
from PyriteUtility.spatial_math import spatial_utilities as su

from PyriteEnvSuites.envs.task.manip_server_layup_env import ManipServerLayupEnv
# from PyriteEnvSuites.envs.task.manip_server_umift_env import ManipServerUMIFTEnv
from PyriteEnvSuites.envs.task.run_layup_scan_periodic import run_layup_scan_periodic
from PyriteEnvSuites.env_runners.rollout_cam_recorder import (
    DEFAULT_ORBBEC_V4L,
    RolloutCamRecorder,
)
from surface.backends.hardware.term_color import print_red, print_yellow

from PyriteEnvSuites.utils.env_utils import (
    pose9g1_to_traj,
    pose9pose9s1a2_to_traj,
    ts_to_js_traj,
)


def flush_matplotlib_figure(fig, pause_s: float = 0.1) -> None:
    """Force a Matplotlib GUI backend to repaint before blocking on stdin."""
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(pause_s)


def _parse_tagged_line(stdout: str, tag: str) -> Optional[str]:
    """Return value from a ``TAG=value`` line in subprocess stdout."""
    match = re.search(rf"^{re.escape(tag)}=(.+)$", stdout, flags=re.MULTILINE)
    if not match:
        return None
    return match.group(1).strip()


def _pose7_with_y_offset(pose7: np.ndarray, dy_m: float) -> np.ndarray:
    out = np.array(pose7, dtype=np.float64, copy=True)
    out[1] += dy_m
    return out


def _stitch_pose7_path(
    poses: List[np.ndarray],
    durations_s: List[float],
    n_per_seg: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate pose7 waypoints; drop duplicate joints between segments."""
    chunks_w: List[np.ndarray] = []
    chunks_t: List[np.ndarray] = []
    t_cursor = 0.0
    for i, (dur, n) in enumerate(zip(durations_s, n_per_seg)):
        alpha = np.linspace(0.0, 1.0, n)
        waypoints = su.pose7_interp(poses[i], poses[i + 1], alpha)
        times = np.linspace(t_cursor, t_cursor + dur, n)
        if i > 0:
            waypoints = waypoints[1:]
            times = times[1:]
        chunks_w.append(waypoints)
        chunks_t.append(times)
        t_cursor += dur
    return np.concatenate(chunks_w, axis=0), np.concatenate(chunks_t, axis=0)


def home_to_pose7(
    env,
    id_list: list,
    ts_pose_initial: list,
    duration_s: float = 5.0,
    n_samples: int = 100,
    wait: bool = True,
    lift_m: float = 0.10,
) -> None:
    """Interpolate from current TCP pose(s) back to episode-start pose7.

    Default path first lifts ``lift_m`` in -Y (base frame, same convention as
    scan park-clear), travels at that height, then descends onto start.
    """
    obs_raw = env.get_observation_from_buffer()
    if lift_m > 0.0:
        n_lift = max(2, int(round(n_samples * 0.2)))
        n_descend = n_lift
        n_transit = max(2, n_samples - n_lift - n_descend)
        durations_s = [
            0.2 * duration_s,
            0.6 * duration_s,
            0.2 * duration_s,
        ]
        n_per_seg = [n_lift, n_transit, n_descend]
        waypoints_by_id: Dict[int, np.ndarray] = {}
        timestamps: Optional[np.ndarray] = None
        for rid in id_list:
            current = np.asarray(obs_raw[f"ts_pose_fb_{rid}"][-1], dtype=np.float64)
            goal = np.asarray(ts_pose_initial[rid], dtype=np.float64)
            current_up = _pose7_with_y_offset(current, -lift_m)
            goal_up = _pose7_with_y_offset(goal, -lift_m)
            waypoints, timestamps = _stitch_pose7_path(
                [current, current_up, goal_up, goal],
                durations_s,
                n_per_seg,
            )
            waypoints_by_id[rid] = waypoints
        assert timestamps is not None
        homing_ts_targets = np.zeros([7 * len(id_list), timestamps.shape[0]])
        for rid in id_list:
            homing_ts_targets[rid * 7 : rid * 7 + 7, :] = waypoints_by_id[rid].T
    else:
        sample_indices = np.linspace(0, 1, n_samples)
        timestamps = sample_indices * duration_s
        homing_ts_targets = np.zeros([7 * len(id_list), n_samples])
        for rid in id_list:
            ts_pose_fb = obs_raw[f"ts_pose_fb_{rid}"][-1]
            pose7_waypoints = su.pose7_interp(
                ts_pose_fb, ts_pose_initial[rid], sample_indices
            )
            homing_ts_targets[0 + rid * 7 : 7 + rid * 7, :] = pose7_waypoints.T
    time_now_s = env.current_hardware_time_s
    env.schedule_controls(
        pose7_cmd=homing_ts_targets,
        timestamps=(timestamps + time_now_s) * 1000,
    )
    if wait:
        time.sleep(duration_s + 0.5)


APPROACH_SPEED_MPS = 0.05
APPROACH_HOVER_M = 0.05
APPROACH_MAX_MESH_M = 0.15


def _slow_move_l(
    env,
    goal_pose7: np.ndarray,
    max_speed_mps: float = APPROACH_SPEED_MPS,
    max_rot_step_deg: Optional[float] = None,
) -> None:
    """Cartesian move of robot 0. Duration keeps the TCP at or under max_speed_mps.

    ``max_rot_step_deg`` splits the slerp so each step stays under that angle.
    The 0.2 rad servo check is between successive commands, and 5 deg is under it.
    """
    obs_raw = env.get_observation_from_buffer()
    current = np.asarray(obs_raw["ts_pose_fb_0"][-1], dtype=np.float64).reshape(7)
    goal = np.asarray(goal_pose7, dtype=np.float64).reshape(7)
    dist = float(np.linalg.norm(goal[:3] - current[:3]))
    duration_s = max(dist / float(max_speed_mps), 0.5)
    n_samples = max(2, int(round(duration_s / 0.02)))
    if max_rot_step_deg is None:
        alpha = np.linspace(0.0, 1.0, n_samples)
        waypoints = su.pose7_interp(current, goal, alpha)
        timestamps = alpha * duration_s
    else:
        waypoints = rotation_capped_waypoints(
            current, goal, max_step_deg=max_rot_step_deg, min_steps=n_samples - 1
        )
        duration_s = max(duration_s, 0.02 * (len(waypoints) - 1))
        timestamps = np.linspace(0.0, duration_s, len(waypoints))
    ids = list(getattr(env, "id_list", [0]))
    if ids == [0]:
        pose_cmd = waypoints.T
    else:
        pose_cmd = np.zeros((7 * len(ids), n_samples))
        for i, rid in enumerate(ids):
            if int(rid) == 0:
                pose_cmd[i * 7 : (i + 1) * 7] = waypoints.T
            else:
                held = np.asarray(obs_raw[f"ts_pose_fb_{rid}"][-1], dtype=np.float64).reshape(7)
                pose_cmd[i * 7 : (i + 1) * 7] = np.repeat(held.reshape(7, 1), n_samples, axis=1)
    env.schedule_controls(
        pose7_cmd=pose_cmd,
        timestamps=(timestamps + env.current_hardware_time_s) * 1000,
    )
    time.sleep(duration_s + 0.3)


def _segment_inside_safe_zone(start_xyz, goal_xyz, safe_zone, n: int = 25) -> bool:
    start_xyz = np.asarray(start_xyz, dtype=np.float64).reshape(3)
    goal_xyz = np.asarray(goal_xyz, dtype=np.float64).reshape(3)
    for t in np.linspace(0.0, 1.0, n):
        if not tcp_inside_safe_zone((1.0 - t) * start_xyz + t * goal_xyz, safe_zone):
            return False
    return True


def _camera_poses_clear(poses_base, T_fixture_from_base, normal, offset) -> bool:
    """True when every D405 housing corner stays above the flange plane."""
    if normal is None:
        return True
    from surface.labels.fixb_labels import pose7_to_Rp
    from surface.backends.hardware.mold_aware_runtime import CAM_TABLE_MARGIN_M, d405_housing_corners_in_tcp

    T = np.asarray(T_fixture_from_base, dtype=np.float64).reshape(4, 4)
    R, p = pose7_to_Rp(np.asarray(poses_base, dtype=np.float64).reshape(-1, 7))
    Rf = np.einsum("ij,njk->nik", T[:3, :3], R)
    pf = (T[:3, :3] @ p.T).T + T[:3, 3]
    corners = d405_housing_corners_in_tcp()
    pts = np.einsum("nij,kj->nki", Rf, corners) + pf[:, None, :]
    clearance = float(offset) - np.einsum("nki,i->nk", pts, np.asarray(normal, dtype=np.float64))
    return bool(np.all(clearance >= CAM_TABLE_MARGIN_M))


def approach_start_pose(
    env,
    start_pose7: np.ndarray,
    field,
    T_fixture_from_base: np.ndarray,
    hardware_config_path: str,
    table_normal=None,
    table_offset=None,
    max_rot_step_deg: Optional[float] = None,
    stop_at_contact: bool = False,
) -> bool:
    """Move to 5 cm back along the tool axis, then straight down that axis.

    The hover used to be 5 cm along the mold normal. On the smooth field that
    normal points into the mold, so the descent started inside the part.
    Both waits are on the caller. Returns False without moving when the pose
    is unreachable, outside the workcell, or a D405 corner meets the flange.
    """
    start = np.asarray(start_pose7, dtype=np.float64).reshape(7)
    start_fix = pose7_change_frame(start, T_fixture_from_base)
    queried = field.query(start_fix[:3])
    sd = float(np.asarray(queried["sd"]).reshape(-1)[0])
    if not np.isfinite(sd) or abs(sd) > APPROACH_MAX_MESH_M:
        print_red(
            f"[approach] Start is {sd * 1e3:.0f} mm from the mold. Not moving."
        )
        return False
    from surface.labels.fixb_labels import pose7_to_Rp

    tool_R, _ = pose7_to_Rp(start_fix.reshape(1, 7))
    tool_z = np.asarray(tool_R, dtype=np.float64).reshape(3, 3)[:, 2]
    hover_fix = start_fix.copy()
    hover_fix[:3] = start_fix[:3] - APPROACH_HOVER_M * tool_z
    hover = pose7_change_frame(hover_fix, np.linalg.inv(T_fixture_from_base))
    safe_zone = read_cartesian_safe_zone(hardware_config_path)
    if safe_zone is None:
        print_red("[approach] No cartesian safe zone in the hardware config. Not moving.")
        return False
    obs_raw = env.get_observation_from_buffer()
    current = np.asarray(obs_raw["ts_pose_fb_0"][-1], dtype=np.float64).reshape(7)
    if not tcp_inside_safe_zone(hover[:3], safe_zone):
        print_red(f"[approach] hover pose is outside the safe zone {safe_zone}. Not moving.")
        return False
    if not _segment_inside_safe_zone(current[:3], hover[:3], safe_zone):
        print_red("[approach] The move to the hover leaves the safe zone. Not moving.")
        return False
    descent_goal = start
    if stop_at_contact:
        alphas = np.linspace(0.0, 1.0, 25)
        samples = (1.0 - alphas)[:, None] * hover_fix[:3] + alphas[:, None] * start_fix[:3]
        sds = np.asarray(field.query(samples)["sd"], dtype=np.float64).reshape(-1)
        alpha = descent_alpha_at_surface(alphas, sds)
        sd_start = float(sds[-1])
        if alpha < 1.0 - 1e-6:
            goal_fix = start_fix.copy()
            goal_fix[:3] = (1.0 - alpha) * hover_fix[:3] + alpha * start_fix[:3]
            descent_goal = pose7_change_frame(
                goal_fix, np.linalg.inv(T_fixture_from_base)
            )
            short_mm = float(np.linalg.norm(goal_fix[:3] - start_fix[:3]) * 1e3)
            print(
                f"[approach] Episode TCP is {-sd_start * 1e3:.1f} mm inside the mold. "
                f"Stopping the descent at the surface, {short_mm:.1f} mm short of that TCP."
            )
        else:
            print(
                f"[approach] Episode TCP is {sd_start * 1e3:.1f} mm outside the mold. "
                "Descending to that pose."
            )
    if not tcp_inside_safe_zone(descent_goal[:3], safe_zone):
        print_red(
            f"[approach] descent pose is outside the safe zone {safe_zone}. Not moving."
        )
        return False
    if not _segment_inside_safe_zone(hover[:3], descent_goal[:3], safe_zone):
        print_red("[approach] The descent leaves the safe zone. Not moving.")
        return False
    to_hover = su.pose7_interp(current, hover, np.linspace(0.0, 1.0, 25))
    descent = su.pose7_interp(hover, descent_goal, np.linspace(0.0, 1.0, 25))
    if not _camera_poses_clear(np.vstack([to_hover, descent]), T_fixture_from_base, table_normal, table_offset):
        print_red("[approach] A D405 corner meets the flange on this path. Not moving.")
        return False
    print(
        "[approach] moveL to 5 cm back along the tool axis, "
        f"at most {APPROACH_SPEED_MPS * 100:.0f} cm/s, then straight down that axis."
    )
    try:
        _slow_move_l(env, hover, max_rot_step_deg=max_rot_step_deg)
    except Exception as exc:
        print_red(f"[approach] Move to the hover failed ({exc}).")
        return False
    input("At the hover. Press Enter to descend to the start pose.")
    print("[approach] descending to the start pose.")
    try:
        _slow_move_l(env, descent_goal, max_rot_step_deg=max_rot_step_deg)
    except Exception as exc:
        print_red(f"[approach] Descent failed ({exc}).")
        return False
    return True


def _pose_txt(pose7) -> str:
    return " ".join(f"{float(v):.5f}" for v in np.asarray(pose7).reshape(7))


def apply_policy_wrist_winding(env, target_pose7, *, python: str, ip: str) -> float:
    """Shift wrist 3 onto the winding that can take the +174 deg return flip.

    Pauses the servo, solves IK of the target pose, joint-moves only wrist 3,
    then resumes. The Cartesian hover runs after this, from that winding.
    """
    if not env.pause_rtde_control():
        raise RuntimeError("pause_rtde_control failed before the wrist-3 move.")
    try:
        current = read_robot_joints_via_rtde(Path(python), ip)
        seeds = wrist3_seeds(current)
        sols = query_wrist_ik(
            python, ip, pose7_to_ur_rotvec(target_pose7), seeds
        )
        path, chosen = plan_wrist_unwind(current, sols)
        if path:
            print(
                "[policy-start] wrist 3 "
                f"{current[5]:.3f} rad. Turning it to {path[-1][5]:.3f} rad "
                f"so the start pose ({chosen:.3f} rad) has room for +174 deg."
            )
            movej_path(python, ip, path)
        else:
            print(
                "[policy-start] wrist 3 "
                f"{current[5]:.3f} rad already leads to {chosen:.3f} rad, "
                "which has room for +174 deg."
            )
        return chosen
    finally:
        if not env.resume_rtde_control():
            raise RuntimeError(
                "resume_rtde_control failed after the wrist-3 move."
            )


def _policy_pose_error(env, target_pose7, field, T_fixture_from_base):
    """Reached pose, tangential/normal gap, angle, and both signed distances."""
    reached = np.asarray(
        env.get_observation_from_buffer()["ts_pose_fb_0"][-1], dtype=np.float64
    ).reshape(7)
    target = np.asarray(target_pose7, dtype=np.float64).reshape(7)
    target_fix = pose7_change_frame(target, T_fixture_from_base)
    reached_fix = pose7_change_frame(reached, T_fixture_from_base)
    target_q = field.query(target_fix[:3])
    reached_q = field.query(reached_fix[:3])
    n_fix = np.asarray(target_q["n_out"], dtype=np.float64).reshape(3)
    n_base = T_fixture_from_base[:3, :3].T @ n_fix
    tangential_m, normal_m = position_parts(reached[:3], target[:3], n_base)
    return {
        "reached": reached,
        "tangential_m": tangential_m,
        "normal_m": normal_m,
        "ang_deg": pose_rotation_deg(target, reached),
        "target_sd": float(np.asarray(target_q["sd"]).reshape(-1)[0]),
        "reached_sd": float(np.asarray(reached_q["sd"]).reshape(-1)[0]),
    }


def _wait_policy_descent(
    env,
    target_pose7,
    field,
    T_fixture_from_base,
    *,
    max_rot_step_deg: float,
    timeout_s: float = 20.0,
) -> dict:
    """Let a slow descent finish. One re-command if it stalls short of an outside TCP.

    The timed move returns after the commanded duration. Admittance reaches the
    hover during the Enter wait and is still short of the episode TCP when that
    wait is not there. Poll until the pose is accepted, the arm stops, or the
    timeout. Signed distance is positive outside the mold.
    """
    deadline = time.time() + float(timeout_s)
    retried = False
    slow_polls = 0
    last_print = 0.0
    prev = None
    prev_t = None
    state = _policy_pose_error(env, target_pose7, field, T_fixture_from_base)
    while True:
        now = time.time()
        state = _policy_pose_error(env, target_pose7, field, T_fixture_from_base)
        allow = allow_normal_gap(
            state["target_sd"], state["reached_sd"], state["normal_m"]
        )
        if position_accepted(
            state["tangential_m"],
            state["normal_m"],
            state["ang_deg"],
            allow_normal=allow,
        ):
            return state
        speed = 0.0
        if prev is not None and prev_t is not None and now > prev_t:
            speed = float(
                np.linalg.norm(state["reached"][:3] - prev[:3]) / (now - prev_t)
            )
        prev = state["reached"].copy()
        prev_t = now
        gap = float(np.hypot(state["tangential_m"], state["normal_m"]))
        if now - last_print >= 1.0:
            print(
                "[policy-start] waiting for the descent. "
                f"{gap * 1e3:.1f} mm left "
                f"({state['tangential_m'] * 1e3:.1f} tangential, "
                f"{state['normal_m'] * 1e3:+.1f} normal), "
                f"reached sd {state['reached_sd'] * 1e3:+.1f} mm, "
                f"episode TCP sd {state['target_sd'] * 1e3:+.1f} mm."
            )
            last_print = now
        stalled = speed < 0.0015
        slow_polls = slow_polls + 1 if stalled else 0
        if slow_polls >= 3 and not retried and state["target_sd"] >= -0.002:
            print("[policy-start] Descent stalled. Commanding the episode TCP again.")
            _slow_move_l(
                env, target_pose7, max_rot_step_deg=max_rot_step_deg
            )
            retried = True
            slow_polls = 0
            prev = None
            continue
        if slow_polls >= 3 or now >= deadline:
            if retried:
                return state
            where = "stopped" if slow_polls >= 3 else "timed out"
            raise RuntimeError(
                "[policy-start] Descent "
                f"{where} {gap * 1e3:.1f} mm from the episode TCP "
                f"({state['tangential_m'] * 1e3:.1f} mm tangential, "
                f"{state['normal_m'] * 1e3:+.1f} mm normal). "
                f"Reached sd {state['reached_sd'] * 1e3:+.1f} mm, "
                f"episode TCP sd {state['target_sd'] * 1e3:+.1f} mm "
                "(positive is outside the mold). Aborting."
            )
        time.sleep(0.2)


def confirm_policy_start_reached(
    env,
    target_pose7,
    *,
    python: str,
    ip: str,
    field,
    T_fixture_from_base,
) -> None:
    """Abort unless the thread is alive, the pose is accepted, and wrist 3 has room."""
    server = getattr(env, "server", None)
    alive = bool(server is not None and server.is_running())
    tangential_m = 0.0
    normal_m = 0.0
    ang_deg = 0.0
    q6 = 0.0
    allow = False
    if alive:
        state = _policy_pose_error(env, target_pose7, field, T_fixture_from_base)
        tangential_m = state["tangential_m"]
        normal_m = state["normal_m"]
        ang_deg = state["ang_deg"]
        allow = allow_normal_gap(
            state["target_sd"], state["reached_sd"], state["normal_m"]
        )
        q6 = float(read_robot_joints_via_rtde(Path(python), ip)[5])
        gap = float(np.hypot(tangential_m, normal_m))
        print(f"[policy-start] target  {_pose_txt(target_pose7)}")
        print(f"[policy-start] reached {_pose_txt(state['reached'])}")
        print(
            f"[policy-start] error {gap * 1e3:.1f} mm "
            f"({tangential_m * 1e3:.1f} tangential, {normal_m * 1e3:+.1f} normal), "
            f"{ang_deg:.1f} deg. "
            f"sd reached {state['reached_sd'] * 1e3:+.1f} mm, "
            f"episode TCP {state['target_sd'] * 1e3:+.1f} mm "
            "(positive is outside). "
            f"wrist 3 {q6:.3f} rad ({np.degrees(q6):.1f} deg)."
        )
    if not alive:
        raise RuntimeError(
            "[policy-start] "
            + arrival_error(False, 0.0, 0.0, 0.0, 0.0)
        )
    wrist_err = arrival_error(True, 0.0, 0.0, 0.0, q6)
    if wrist_err:
        raise RuntimeError(f"[policy-start] {wrist_err}")
    if not position_accepted(
        tangential_m, normal_m, ang_deg, allow_normal=allow
    ):
        gap = float(np.hypot(tangential_m, normal_m))
        print_red(
            "[policy-start] WARNING TCP is outside "
            f"5 mm / 3 deg ({gap * 1e3:.1f} mm, {ang_deg:.1f} deg) "
            "after the re-command. Continuing to the 8 s lookback."
        )


def move_to_dataset_start_pose(
    env,
    id_list: list,
    *,
    dataset_zarr: Optional[Path],
    hardware_config_path: str,
) -> bool:
    """Move robot 0 to the demonstrated start closest to the median.

    Uses the same lift-travel-descend path as ``home_to_pose7``. Does not
    change the startup pose that menu option ``r`` returns to. Returns False
    without moving when the dataset or the safe zone rejects the goal.
    """
    if dataset_zarr is None:
        print_red(
            "[dataset-start] No local dataset zarr for this checkpoint. "
            "Staying at the current pose."
        )
        return False
    try:
        episode_name, pose_src, median_xyz = central_episode_start(
            dataset_zarr, episode_name=DATASET_START_EPISODE
        )
    except Exception as exc:
        print_red(f"[dataset-start] Could not read start poses ({exc}).")
        return False
    if dataset_poses_are_fixture(dataset_zarr):
        T_fixture_from_base = load_workcell_extrinsics().T_fixture_from_right_base
        pose_base = pose7_change_frame(pose_src, np.linalg.inv(T_fixture_from_base))
        frame_note = "fixture -> right_base"
    else:
        pose_base = np.asarray(pose_src, dtype=np.float64).reshape(7)
        frame_note = "dataset frame (not tagged fixture)"
    dist_mm = float(np.linalg.norm(pose_src[:3] - median_xyz) * 1000.0)
    return _confirm_and_move(
        env,
        id_list,
        pose_base.reshape(7),
        hardware_config_path,
        (
            f"{episode_name} from {dataset_zarr.name} "
            f"({frame_note}), {dist_mm:.1f} mm from the median start"
        ),
    )


def move_to_trainmold_start_pose(env, id_list: list, *, hardware_config_path: str) -> bool:
    """Move to the training-mold xyz with the last good start orientation."""
    from surface.backends.hardware.dataset_start_pose import trainmold_start_pose7

    return _confirm_and_move(
        env,
        id_list,
        trainmold_start_pose7(),
        hardware_config_path,
        "training-mold start (fixed xyz, orientation from the wall-tracking run)",
    )


def _confirm_and_move(env, id_list, pose_base, hardware_config_path: str, label: str) -> bool:
    """Print the right-base target and move only after a y."""
    goal = np.asarray(pose_base, dtype=np.float64).reshape(7)
    print(f"[dataset-start] {label}")
    print(
        "[dataset-start] target right_base pose7 "
        + " ".join(f"{float(v):.5f}" for v in goal)
    )
    safe_zone = read_cartesian_safe_zone(hardware_config_path)
    if safe_zone is not None and not tcp_inside_safe_zone(goal[:3], safe_zone):
        print_red(
            "[dataset-start] Goal is outside the cartesian safe zone "
            f"{safe_zone}. Not moving."
        )
        return False
    answer = input("[dataset-start] Move to this pose? Type y to move: ").strip().lower()
    if answer != "y":
        print("[dataset-start] Not moving.")
        return False
    goals = []
    obs_raw = env.get_observation_from_buffer()
    for rid in id_list:
        if rid == 0:
            goals.append(goal)
        else:
            goals.append(np.asarray(obs_raw[f"ts_pose_fb_{rid}"][-1], dtype=np.float64))
    print("[dataset-start] Lifting, traveling, then descending onto that pose.")
    home_to_pose7(env, id_list, goals, duration_s=5.0, wait=True)
    return True


def read_robot_joints_via_rtde(
    keyence_python: Path,
    robot_ip: str,
) -> List[float]:
    """Read actual Q via RTDE receive (coexists with ManipServer control)."""
    code = (
        "from rtde_receive import RTDEReceiveInterface\n"
        f"r = RTDEReceiveInterface(hostname={robot_ip!r})\n"
        "print(','.join(map(str, r.getActualQ())))\n"
        "r.disconnect()\n"
    )
    proc = subprocess.run(
        [str(keyence_python), "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to read joints from {robot_ip}: {proc.stderr.strip()}"
        )
    joints = [float(x) for x in proc.stdout.strip().split(",") if x.strip()]
    if len(joints) != 6:
        raise RuntimeError(f"Expected 6 joints, got {joints!r} from {robot_ip}")
    return joints


def scan_reference_from_env() -> Tuple[Optional[Path], Optional[Path]]:
    """Scan-only mesh and yaml. These do not feed the policy.

    UMIFT_SCAN_MOLD_FIELD and UMIFT_SCAN_EXTRINSICS are both set or both unset.
    """
    field = os.environ.get("UMIFT_SCAN_MOLD_FIELD", "").strip()
    extrinsics = os.environ.get("UMIFT_SCAN_EXTRINSICS", "").strip()
    if bool(field) != bool(extrinsics):
        raise RuntimeError(
            "Set both UMIFT_SCAN_MOLD_FIELD and UMIFT_SCAN_EXTRINSICS, or neither."
        )
    if not field:
        return None, None
    field_path = Path(field)
    extrinsics_path = Path(extrinsics)
    if not field_path.is_file():
        raise FileNotFoundError(f"UMIFT_SCAN_MOLD_FIELD not found: {field_path}")
    if not extrinsics_path.is_file():
        raise FileNotFoundError(
            f"UMIFT_SCAN_EXTRINSICS not found: {extrinsics_path}"
        )
    return field_path, extrinsics_path


def run_compare_pointcloud(
    *,
    keyence_python: Path,
    keyence_ws: Path,
    compare_script: Path,
    episode_id: int,
    high_ply: Path,
    low_ply: Path,
    png_path: Path,
    score_json: Path,
    session_dir: Path,
    zones_config: Optional[Path] = None,
    scan_field: Optional[Path] = None,
    scan_extrinsics: Optional[Path] = None,
) -> Dict[str, Any]:
    """Blocking compare; safe to run in a background thread."""
    if (scan_field is None) != (scan_extrinsics is None):
        raise RuntimeError("scan_field and scan_extrinsics must be passed together.")
    if scan_field is not None:
        print(
            f"[layup-eval] [bg] Episode {episode_id}: comparing "
            f"{high_ply.name} vs mesh {scan_field}"
        )
    else:
        print(
            f"[layup-eval] [bg] Episode {episode_id}: comparing "
            f"{high_ply.name} vs {low_ply.name}..."
        )
    cmd = [
        str(keyence_python),
        str(compare_script),
        "--high",
        str(high_ply),
        "--no-show",
        "--png",
        str(png_path),
        "--score-json",
        str(score_json),
    ]
    if scan_field is not None:
        cmd.extend(
            [
                "--scan-field",
                str(scan_field),
                "--scan-extrinsics",
                str(scan_extrinsics),
                "--no-align-base",
            ]
        )
    else:
        cmd.extend(["--low", str(low_ply)])
    if zones_config is not None:
        cmd.extend(["--zones-config", str(zones_config)])
    cmp_proc = subprocess.run(
        cmd,
        cwd=str(keyence_ws),
        capture_output=True,
        text=True,
        check=False,
    )
    if cmp_proc.stdout:
        print(cmp_proc.stdout, flush=True)
    if cmp_proc.stderr:
        print(cmp_proc.stderr, flush=True)
    if cmp_proc.returncode != 0:
        raise RuntimeError(
            "compare_pointcloud_distance failed with code "
            f"{cmp_proc.returncode}"
        )
    zones: Optional[Dict[str, Any]] = None
    zones_axis: Optional[str] = None
    if score_json.is_file():
        score = json.loads(score_json.read_text(encoding="utf-8"))
        mean_mm = float(score["mean_mm"])
        heatmap = str(score.get("png", png_path))
        raw_zones = score.get("zones")
        if isinstance(raw_zones, dict):
            zones = raw_zones
            zones_axis = score.get("eval_zones_axis")
    else:
        mean_s = _parse_tagged_line(cmp_proc.stdout, "EVAL_MEAN_MM")
        if mean_s is None:
            raise RuntimeError(
                "Could not parse EVAL_MEAN_MM from compare output"
            )
        mean_mm = float(mean_s)
        heatmap = str(png_path)
    result: Dict[str, Any] = {
        "episode_id": int(episode_id),
        "mean_mm": float(mean_mm),
        "heatmap_png": str(heatmap),
        "session_dir": str(session_dir),
        "high_ply": str(high_ply),
        "low_ply": str(scan_field if scan_field is not None else low_ply),
        "scan_mold_field": None if scan_field is None else str(scan_field),
        "scan_extrinsics": None if scan_extrinsics is None else str(scan_extrinsics),
    }
    if zones is not None:
        result["zones"] = zones
        if zones_axis is not None:
            result["eval_zones_axis"] = zones_axis
    print(
        f"[layup-eval] [bg] Episode {episode_id} mean distance: "
        f"{result['mean_mm']:.3f} mm"
    )
    if zones:
        zone_bits = []
        for name, z in zones.items():
            mean_z = z.get("mean_mm")
            count = int(z.get("count", 0))
            if mean_z is None or count <= 0:
                zone_bits.append(f"{name}=n/a")
            else:
                zone_bits.append(f"{name}={float(mean_z):.3f}mm")
        print(
            f"[layup-eval] [bg] Episode {episode_id} zones: "
            + ", ".join(zone_bits)
        )
    print(f"[layup-eval] [bg] Heatmap: {result['heatmap_png']}")
    return result


def gt_replay_rollout_id(episode: int, ts: int) -> str:
    """Folder name for a label replay: gt_replay_ep{N}_{unix}."""
    return f"gt_replay_ep{int(episode)}_{int(ts)}"


def make_rollout_id(ckpt_path: str, episode_id: int, ts: Optional[int] = None) -> str:
    """policy_e{epoch}_rollout{N}_{unix_ts} from ckpt path."""
    p = Path(ckpt_path)
    policy = p.parent.name or "policy"
    m = re.search(r"epoch[=_]?(\d+)", p.stem, flags=re.IGNORECASE)
    epoch = int(m.group(1)) if m else -1
    ts = int(time.time()) if ts is None else int(ts)
    return f"{policy}_e{epoch}_rollout{int(episode_id)}_{ts}"


# Pose-action chunks (absolute fixture r1 and relative r1rel) should start at
# the measured TCP. The r1 epoch-195 spike was an absolute pose. Reject the
# chunk above this instead of commanding it. Fix B r2/r3/r4 are decoded
# separately and are not passed through this gate.
FIRST_POSE_GATE_M = 0.025
FIRST_POSE_GATE_DEG = 10.0


def first_pose_ok(target_se3: np.ndarray, current_pose7: np.ndarray) -> Tuple[bool, float, float]:
    """True when the first commanded pose is within 25 mm and 10 deg of the TCP."""
    cur = su.pose7_to_SE3(np.asarray(current_pose7, dtype=np.float64).reshape(7))
    step0 = np.asarray(target_se3, dtype=np.float64).reshape(-1, 4, 4)[0]
    dist_m = float(np.linalg.norm(step0[:3, 3] - cur[:3, 3]))
    rel = cur[:3, :3].T @ step0[:3, :3]
    ang_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec())))
    ok = dist_m <= FIRST_POSE_GATE_M and ang_deg <= FIRST_POSE_GATE_DEG
    return ok, dist_m, ang_deg


def tool_tilt_deg(R_tool: np.ndarray, R_field: np.ndarray, R_off: np.ndarray) -> float:
    """Acute post-R_off tilt (demo median ~28°). R_* are 3x3."""
    M = (R_field.T @ R_tool) @ R_off.T
    tilt = float(np.degrees(np.arccos(np.clip(M[2, 2], -1.0, 1.0))))
    return min(tilt, 180.0 - tilt)


def pose7_batch_to_fixture(pose7: np.ndarray, T_fixture_from_base: np.ndarray) -> np.ndarray:
    """Map pose7 batch (…,7) from right_base → fixture (mold / FixB frame)."""
    from surface.labels.fixb_labels import Rp_to_pose7, pose7_to_Rp

    pose7 = np.asarray(pose7, dtype=np.float64)
    flat = pose7.reshape(-1, 7)
    R, p = pose7_to_Rp(flat)
    T = np.asarray(T_fixture_from_base, dtype=np.float64)
    Rf = np.einsum("ij,njk->nik", T[:3, :3], R)
    pf = (T[:3, :3] @ p.T).T + T[:3, 3]
    return Rp_to_pose7(Rf, pf).reshape(pose7.shape)


def se3_batch_fixture_to_base(
    R: np.ndarray, p: np.ndarray, T_fixture_from_base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Map decoded (R,p) from fixture → right_base for robot commands."""
    T_WF = np.linalg.inv(np.asarray(T_fixture_from_base, dtype=np.float64))
    Rb = np.einsum("ij,njk->nik", T_WF[:3, :3], R)
    pb = (T_WF[:3, :3] @ np.asarray(p, dtype=np.float64).T).T + T_WF[:3, 3]
    return Rb, pb


def summarize_mold_rollout(
    *,
    sd: np.ndarray,
    force: np.ndarray,
    tilt: np.ndarray,
    seam_mm: List[float],
    seam_deg: List[float],
    n_clamp_steps: int,
    n_action_steps: int,
    n_safety_stops: int,
    safety_stop_reasons: List[str],
    demo_tilt_median_deg: float = 28.0,
    contact_sd_m: float = 0.003,
) -> Dict[str, Any]:
    sd = np.asarray(sd, dtype=np.float64).reshape(-1)
    force = np.asarray(force, dtype=np.float64).reshape(-1)
    tilt = np.asarray(tilt, dtype=np.float64).reshape(-1)
    contact = sd < contact_sd_m if sd.size else np.zeros(0, dtype=bool)
    sd_c = sd[contact] if contact.any() else np.array([], dtype=np.float64)
    tilt_c = tilt[contact] if contact.any() else tilt
    return {
        "contact_fraction": float(contact.mean()) if contact.size else 0.0,
        "sd_contact_mean_m": float(sd_c.mean()) if sd_c.size else None,
        "sd_contact_std_m": float(sd_c.std()) if sd_c.size else None,
        "force_mean_n": float(force.mean()) if force.size else None,
        "force_peak_n": float(force.max()) if force.size else None,
        "tilt_contact_median_deg": float(np.median(tilt_c)) if tilt_c.size else None,
        "tilt_vs_demo_median_deg": (
            float(np.median(tilt_c) - demo_tilt_median_deg) if tilt_c.size else None
        ),
        "demo_tilt_median_deg": float(demo_tilt_median_deg),
        "seam_jump_max_mm": float(np.max(seam_mm)) if seam_mm else None,
        "seam_jump_max_deg": float(np.max(seam_deg)) if seam_deg else None,
        "clamp_fraction": (
            float(n_clamp_steps) / float(n_action_steps) if n_action_steps > 0 else 0.0
        ),
        "n_clamp_steps": int(n_clamp_steps),
        "n_action_steps": int(n_action_steps),
        "n_safety_stops": int(n_safety_stops),
        "safety_stop_reasons": list(safety_stop_reasons),
        "n_samples": int(sd.size),
    }


def print_mold_rollout_summary(summary: Dict[str, Any], rollout_id: str) -> None:
    def _f(key: str, unit: str = "", scale: float = 1.0) -> str:
        v = summary.get(key)
        if v is None:
            return "n/a"
        return f"{float(v) * scale:.4g}{unit}"

    print(f"\n========== Rollout summary ({rollout_id}) ==========")
    print(f"  contact_fraction:     {_f('contact_fraction')}")
    print(
        f"  sd_contact mean/std:  {_f('sd_contact_mean_m', ' m')} / "
        f"{_f('sd_contact_std_m', ' m')}"
    )
    print(
        f"  force mean/peak:      {_f('force_mean_n', ' N')} / "
        f"{_f('force_peak_n', ' N')}"
    )
    print(
        f"  tilt_contact median:  {_f('tilt_contact_median_deg', ' deg')} "
        f"(vs demo {_f('demo_tilt_median_deg', ' deg')}: "
        f"{_f('tilt_vs_demo_median_deg', ' deg')})"
    )
    print(
        f"  seam_jump max:        {_f('seam_jump_max_mm', ' mm')} / "
        f"{_f('seam_jump_max_deg', ' deg')}"
    )
    print(
        f"  clamp_fraction:       {_f('clamp_fraction')} "
        f"({summary.get('n_clamp_steps', 0)}/{summary.get('n_action_steps', 0)} steps)"
    )
    print(
        f"  safety_stops:         {summary.get('n_safety_stops', 0)} "
        f"{summary.get('safety_stop_reasons', [])}"
    )
    print("===================================================\n")


def run_layup_scan_eval(
    *,
    env,
    episode_id: int,
    control_para: dict,
    right_return_joints: List[float],
    compare_executor: ThreadPoolExecutor,
    session_name: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> Future:
    """Pause RTDE, scan + restore right, resume RTDE, compare in background.

    Returns a Future that yields the score dict when compare finishes.
    """
    keyence_ws = Path(control_para["keyence_ws"])
    keyence_python = Path(control_para["keyence_python"])
    scan_field, scan_extrinsics = scan_reference_from_env()
    low_ply = Path(control_para["layup_eval_low_ply"])
    if scan_field is None and not low_ply.is_file():
        raise FileNotFoundError(
            f"layup_eval_low_ply not found: {low_ply}. "
            "Set control_para['layup_eval_low_ply'] to the reference PLY."
        )
    if scan_field is not None:
        print(
            f"[layup-eval] scoring against mesh {scan_field} "
            f"placed by {scan_extrinsics}"
        )
    if not keyence_python.is_file():
        raise FileNotFoundError(f"keyence_python not found: {keyence_python}")
    if len(right_return_joints) != 6:
        raise ValueError(
            f"right_return_joints must be length 6, got {len(right_return_joints)}"
        )

    if session_name is None:
        session_name = f"inference_ep{episode_id}_{int(time.time())}"
    scan_script = keyence_ws / "scripts" / "run_layup_scan.py"
    compare_script = keyence_ws / "utils" / "compare_pointcloud_distance.py"
    zones_config = keyence_ws / "config" / "layup_scan.yaml"
    joints_csv = ",".join(f"{q:.9g}" for q in right_return_joints)

    print(f"[layup-eval] Pausing RTDE control for episode {episode_id}...")
    if not env.pause_rtde_control():
        raise RuntimeError("pause_rtde_control failed")

    session_dir: Optional[Path] = None
    high_ply: Optional[Path] = None
    scan_error: Optional[BaseException] = None
    try:
        try:
            print(
                f"[layup-eval] Running layup scan ({session_name}); "
                "right arm returns via RTDE moveJ after scan..."
            )
            # Use --flag=value so joint values starting with '-' are not
            # parsed as new argparse options.
            scan_cmd = [
                str(keyence_python),
                str(scan_script),
                "--session-name",
                session_name,
                f"--right-return-joints={joints_csv}",
            ]
            if output_dir is not None:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                scan_cmd.extend(["--output-dir", str(output_dir)])
            scan_proc = subprocess.run(
                scan_cmd,
                cwd=str(keyence_ws),
                capture_output=True,
                text=True,
                check=False,
            )
            print(scan_proc.stdout)
            if scan_proc.stderr:
                print(scan_proc.stderr, flush=True)
            if scan_proc.returncode != 0:
                raise RuntimeError(
                    f"run_layup_scan failed with code {scan_proc.returncode}"
                )
            session_dir_s = _parse_tagged_line(scan_proc.stdout, "LAYUP_SESSION_DIR")
            if not session_dir_s:
                raise RuntimeError(
                    "Could not parse LAYUP_SESSION_DIR from scan output"
                )
            session_dir = Path(session_dir_s)
            high_ply = session_dir / "merged.ply"
            if not high_ply.is_file():
                raise FileNotFoundError(
                    f"Expected merged cloud missing: {high_ply}"
                )
        except BaseException as exc:
            scan_error = exc
    finally:
        print("[layup-eval] Resuming RTDE control...")
        if not env.resume_rtde_control():
            raise RuntimeError("resume_rtde_control failed") from scan_error

    if scan_error is not None:
        raise scan_error
    assert session_dir is not None and high_ply is not None

    png_path = session_dir / "distance_heatmap.png"
    score_json = session_dir / "eval_score.json"
    print(
        f"[layup-eval] Scan done for episode {episode_id}; "
        "starting compare in background so the next episode can begin."
    )
    return compare_executor.submit(
        run_compare_pointcloud,
        keyence_python=keyence_python,
        keyence_ws=keyence_ws,
        compare_script=compare_script,
        episode_id=int(episode_id),
        high_ply=high_ply,
        low_ply=low_ply,
        png_path=png_path,
        score_json=score_json,
        session_dir=session_dir,
        zones_config=zones_config if zones_config.is_file() else None,
        scan_field=scan_field,
        scan_extrinsics=scan_extrinsics,
    )


def collect_layup_eval_futures(
    futures: List[Future],
    *,
    wait: bool,
) -> List[Dict[str, Any]]:
    """Collect finished (or all, if wait) compare futures into result dicts."""
    results: List[Dict[str, Any]] = []
    still_pending: List[Future] = []
    for fut in futures:
        if not wait and not fut.done():
            still_pending.append(fut)
            continue
        try:
            results.append(fut.result())
        except Exception as exc:
            print(f"[layup-eval] Background compare FAILED: {exc}")
    futures[:] = still_pending
    results.sort(key=lambda r: r["episode_id"])
    return results


def print_layup_eval_summary(results: List[Dict[str, Any]]) -> None:
    print("\n========== Layup scan evaluation summary ==========")
    if not results:
        print("(no evaluations run)")
        print("===================================================\n")
        return
    zone_names: List[str] = []
    for r in results:
        for name in (r.get("zones") or {}):
            if name not in zone_names:
                zone_names.append(name)
    zone_hdr = "".join(f"  {name:>10}" for name in zone_names)
    print(f"{'Episode':>8}  {'mean_mm':>10}{zone_hdr}  heatmap")
    for r in results:
        zone_cols = ""
        zones = r.get("zones") or {}
        for name in zone_names:
            z = zones.get(name) or {}
            mean_z = z.get("mean_mm")
            count = int(z.get("count", 0))
            if mean_z is None or count <= 0:
                zone_cols += f"  {'n/a':>10}"
            else:
                zone_cols += f"  {float(mean_z):>10.3f}"
        print(
            f"{r['episode_id']:>8}  {r['mean_mm']:>10.3f}{zone_cols}  "
            f"{r['heatmap_png']}"
        )
    print("===================================================\n")


def layup_eval_json_path(ckpt_path: Path) -> Path:
    """JSON path adjacent to the checkpoint: ``<stem>_layup_eval.json``."""
    return ckpt_path.with_name(f"{ckpt_path.stem}_layup_eval.json")


def save_layup_eval_results(
    ckpt_path: Path,
    results: List[Dict[str, Any]],
) -> Optional[Path]:
    """Append layup-eval results to JSON next to the checkpoint.

    Re-running on the same ckpt merges into any existing file rather than
    overwriting prior episode scores.
    """
    if not results:
        return None
    out_path = layup_eval_json_path(ckpt_path)
    existing: List[Dict[str, Any]] = []
    if out_path.is_file():
        try:
            prior = json.loads(out_path.read_text(encoding="utf-8"))
            prior_eps = prior.get("episodes")
            if isinstance(prior_eps, list):
                existing = prior_eps
            else:
                print(
                    f"[layup-eval] WARNING: {out_path} has no episodes list; "
                    "starting fresh merge from new results only."
                )
        except (json.JSONDecodeError, OSError) as exc:
            print(
                f"[layup-eval] WARNING: could not read {out_path} ({exc}); "
                "overwriting with this run's results."
            )
    merged = existing + list(results)
    payload = {
        "ckpt_path": str(ckpt_path),
        "num_episodes": len(merged),
        "episodes": merged,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[layup-eval] Wrote results: {out_path} "
        f"(appended {len(results)}, total {len(merged)})"
    )
    return out_path


def _stiffness_6x6n_to_per_step(stiffness_6x6n: np.ndarray) -> np.ndarray:
    """Convert (6, 6*N) packed stiffness to (N, 6, 6)."""
    n = stiffness_6x6n.shape[1] // 6
    return stiffness_6x6n.reshape(6, n, 6).transpose(1, 0, 2).copy()


def _stiffness_per_step_to_6x6n(stiffness_per_step: np.ndarray) -> np.ndarray:
    """Convert (N, 6, 6) stiffness back to (6, 6*N)."""
    n = stiffness_per_step.shape[0]
    return stiffness_per_step.transpose(1, 0, 2).reshape(6, 6 * n).copy()


def make_action_chunk_ensemblers(
    id_list: list,
    decay_m: float = 0.0,
) -> dict:
    """One pose ensembler per robot. Same constructor the r1rel replay uses."""
    return {rid: make_pose_ensembler(decay_m) for rid in id_list}


if "PYRITE_CHECKPOINT_FOLDERS" not in os.environ:
    raise ValueError("Please set the environment variable PYRITE_CHECKPOINT_FOLDERS")
if "PYRITE_HARDWARE_CONFIG_FOLDERS" not in os.environ:
    raise ValueError(
        "Please set the environment variable PYRITE_HARDWARE_CONFIG_FOLDERS"
    )

if "PYRITE_CONTROL_LOG_FOLDERS" not in os.environ:
    raise ValueError("Please set the environment variable PYRITE_CONTROL_LOG_FOLDERS")

checkpoint_folder_path = os.environ.get("PYRITE_CHECKPOINT_FOLDERS")
hardware_config_folder_path = os.environ.get("PYRITE_HARDWARE_CONFIG_FOLDERS")
control_log_folder_path = os.environ.get("PYRITE_CONTROL_LOG_FOLDERS")
# One run directory, when surface/backends/hardware/run_rollout.sh --out_dir (or UMIFT_RUN_DIR) is set.
# Unset keeps logs under PYRITE_CONTROL_LOG_FOLDERS.
_run_dir = os.environ.get("UMIFT_RUN_DIR", "").strip()
if _run_dir:
    control_log_folder_path = _run_dir


def resolve_realsense_serial(hardware_config_path: str) -> Optional[str]:
    """Resolve D405 serial for pyrealsense2 (env var overrides yaml)."""
    serial = os.environ.get("UMIFT_REALSENSE_SERIAL")
    if serial:
        return serial
    with open(hardware_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("realsense_serial")


def log_raw_vision_to_obs_inference(obs_inference, obs_raw: dict, robot_id: int) -> None:
    """Persist all buffered RGB/depth frames and timestamps for one horizon."""
    rgb_key = f"rgb_{robot_id}"
    ultrawide_key = f"ultrawide_{robot_id}"
    depth_key = f"depth_{robot_id}"

    image_key = rgb_key if rgb_key in obs_raw else ultrawide_key if ultrawide_key in obs_raw else None
    if image_key is not None:
        frames = np.asarray(obs_raw[image_key])
        if frames.ndim >= 3 and frames.shape[0] > 0:
            obs_inference.create_dataset(image_key, data=frames)
            ts_key = (
                f"rgb_time_stamps_{robot_id}"
                if image_key == rgb_key
                else f"ultrawide_time_stamps_{robot_id}"
            )
            if ts_key in obs_raw:
                obs_inference.create_dataset(
                    ts_key,
                    data=np.asarray(obs_raw[ts_key], dtype=np.float64).reshape(-1),
                )

    if depth_key in obs_raw:
        depth_frames = np.asarray(obs_raw[depth_key])
        if depth_frames.ndim >= 3 and depth_frames.shape[0] > 0:
            obs_inference.create_dataset(depth_key, data=depth_frames)
            depth_ts_key = f"depth_time_stamps_{robot_id}"
            if depth_ts_key in obs_raw:
                obs_inference.create_dataset(
                    depth_ts_key,
                    data=np.asarray(obs_raw[depth_ts_key], dtype=np.float64).reshape(-1),
                )


def _vt_clamp_applies(mold_runtime, r4vt: bool, mold_run_type: str) -> bool:
    """Both r1rel runners. r4 decode keeps its own virtual target."""
    if mold_runtime is None or r4vt or mold_run_type != "r1_world_world":
        return False
    from surface.backends.hardware.mold_aware_runtime import vt_clamp_enabled

    return bool(vt_clamp_enabled())


def _clamp_vt_se3(mold_runtime, nominal_se3, vt_se3, T_fixture_from_base):
    from surface.backends.hardware.mold_aware_runtime import clamp_virtual_target_xyz

    vt = np.array(vt_se3, copy=True, dtype=np.float64)
    clamped, report = clamp_virtual_target_xyz(
        mold_runtime, nominal_se3[:, :3, 3], vt[:, :3, 3], T_fixture_from_base
    )
    vt[:, :3, 3] = clamped
    return vt, report


def _clamp_sent_vt(
    mold_runtime,
    nominal_pose7,
    vt_pose7,
    stiffness_6x6n,
    measured_pose7,
    T_fixture_from_base,
):
    """Clamp the executed virtual target. Rebuild K only when a step moved."""
    from surface.backends.hardware.mold_aware_runtime import clamp_command_xyz, stiffness_after_vt_clamp

    nominal = np.array(nominal_pose7, copy=True, dtype=np.float64)
    vt = np.array(vt_pose7, copy=True, dtype=np.float64)
    nominal_xyz, clamped, report = clamp_command_xyz(
        mold_runtime,
        nominal[:, :3],
        vt[:, :3],
        T_fixture_from_base,
        measured_pose7,
    )
    nominal[:, :3] = nominal_xyz
    vt[:, :3] = clamped
    if not np.any(report["vt_clamp_fired"]):
        return nominal, vt, stiffness_6x6n, report
    # Accum shifts both poses equally, so the stiffness axis is unchanged.
    accum_only = "vt_accum_fired" in report and not np.any(
        np.asarray(report["vt_clamp_fired"]) & ~np.asarray(report["vt_accum_fired"])
    )
    if accum_only:
        return nominal, vt, stiffness_6x6n, report
    mats = _stiffness_6x6n_to_per_step(stiffness_6x6n)
    press_k = np.array(
        [np.linalg.eigvalsh(np.asarray(M[:3, :3], dtype=np.float64))[0] for M in mats],
        dtype=np.float64,
    )
    stiffness = stiffness_after_vt_clamp(
        nominal,
        vt,
        press_k,
        np.asarray(measured_pose7, dtype=np.float64).reshape(7),
    )
    return nominal, vt, stiffness, report


def _print_caps(control_para, r4vt: bool, mold_field=None, extrinsics_path=None) -> None:
    """One console line of every cap this process will enforce. Unset prints as off."""
    from surface.backends.hardware.mold_aware_runtime import (
        HIST_OFF_AXIS_N_PER_M,
        HIST_ROT_NM_PER_RAD,
        hist_stiffness_enabled,
        vt_accum_limit_m,
        vt_clamp_enabled,
        vt_clamp_limits_m,
        vt_lateral_mode,
        vt_max_hover_m,
    )

    ensemble = "on" if control_para.get("enable_ensemble_chunking", True) else "off"
    decay = float(control_para.get("ensemble_decay_m", 0.01))
    mode = "action_blend" if r4vt else "pose"
    depth_feed = "zeroed" if control_para.get("set_depth_to_zero", True) else "live"
    if not vt_clamp_enabled():
        vt = "vt_clamp=off depth=off lateral=off mode=off hover=off accum=off"
    else:
        depth_m, lateral_default_m = vt_clamp_limits_m()
        lat_mode = vt_lateral_mode()
        raw_lat = os.environ.get("UMIFT_VT_MAX_LATERAL_MM", "").strip()
        if lat_mode == "accum" and raw_lat == "":
            lateral_txt = "off"
        elif raw_lat == "":
            lateral_txt = f"{lateral_default_m * 1000:.1f} mm"
        else:
            lateral_txt = f"{float(raw_lat):.1f} mm"
        hover = vt_max_hover_m()
        hover_txt = "off" if hover is None else f"{hover * 1000:.1f} mm"
        accum_txt = (
            f"{vt_accum_limit_m() * 1000:.1f} mm" if lat_mode == "accum" else "off"
        )
        vt = (
            f"vt_clamp=on depth={depth_m * 1000:.1f} mm lateral={lateral_txt} "
            f"mode={lat_mode} hover={hover_txt} accum={accum_txt}"
        )
    if hist_stiffness_enabled():
        rot = ", ".join(f"{value:.0f}" for value in HIST_ROT_NM_PER_RAD)
        hist = (
            f"hist=on tangential={HIST_OFF_AXIS_N_PER_M:.0f} N/m "
            f"rot=[{rot}] Nm/rad"
        )
    else:
        hist = "hist=off tangential=off"
    floor = read_press_stiffness_floor()
    floor_txt = "off" if floor is None else f"{floor:.0f} N/m"
    jump = os.environ.get("UMIFT_FOLLOW_JUMP_GUARD", "").strip().lower()
    if jump in ("1", "true", "yes", "on"):
        jump_txt = f"on {os.environ.get('UMIFT_FOLLOW_MAX_STEP_DEG', '10')} deg"
    else:
        jump_txt = "off"
    if os.environ.get("UMIFT_R1REL_LOCAL") == "1":
        from surface.backends.hardware.r1rel_local import DECODE_CLAMP_MAX_DEG, FOLLOW_OMEGA_DEG_S

        local = (
            f"decode_vs_clamp={DECODE_CLAMP_MAX_DEG:.0f} deg "
            f"follow_rate={FOLLOW_OMEGA_DEG_S:.0f} deg/s"
        )
    else:
        local = "decode_vs_clamp=off follow_rate=off"
    field_txt = "off" if not mold_field else str(mold_field)
    ext_txt = "off" if not extrinsics_path else str(extrinsics_path)
    scan_mesh, scan_yaml = scan_reference_from_env()
    scan_mesh_txt = "off" if scan_mesh is None else str(scan_mesh)
    scan_yaml_txt = "off" if scan_yaml is None else str(scan_yaml)
    print(
        f"[caps] ensemble={ensemble} decay={decay:g} mode={mode} depth={depth_feed} "
        f"exec={int(control_para['sparse_execution_horizon'])} "
        f"slow={float(control_para['slow_down_factor']):g} {vt} {hist} "
        f"stiffness_floor={floor_txt} follow_jump={jump_txt} {local} "
        f"mold_field={field_txt} extrinsics={ext_txt} "
        f"scan_mesh={scan_mesh_txt} scan_extrinsics={scan_yaml_txt}",
        flush=True,
    )


def _print_vt_clamp(report: dict) -> None:
    fired = np.asarray(report["vt_clamp_fired"])
    n_fired = int(np.sum(fired))
    if n_fired == 0:
        return
    print(
        "[vt-clamp] "
        f"fired {n_fired}/{len(fired)} "
        f"depth {float(np.max(report['vt_depth_raw_m'])) * 1000:.0f}"
        f"->{float(np.max(report['vt_depth_clamped_m'])) * 1000:.0f} mm "
        f"lateral {float(np.max(report['vt_lateral_raw_m'])) * 1000:.0f}"
        f"->{float(np.max(report['vt_lateral_clamped_m'])) * 1000:.0f} mm"
        + (
            ""
            if "vt_accum_drift_m" not in report
            else (
                f" accum {float(report['vt_accum_drift_m'][0]) * 1000:.1f} mm"
                f" excess {float(report['vt_accum_excess_m'][0]) * 1000:.1f} mm"
            )
        )
    )


def log_horizon(
    log,
    horizon_count: int,
    id_list: list,
    exe_horizon: int,
    outputs_ts_targets,
    outputs_ts_nominal_targets,
    outputs_ts_stiffnesses,
    timestamps,
    action_start_time_s: float,
    obs_raw: dict,
    env,
    controller: ModelPredictiveController,
    obs_task: dict,
    shape_meta: dict,
    log_policy_vision: bool,
    scan_encoder_stats: Optional[dict] = None,
    stiffness_trace: Optional[dict] = None,
    vt_clamp_report: Optional[dict] = None,
    raw_action: Optional[np.ndarray] = None,
) -> None:
    """Write one MPC horizon to the episode control log (executed slice only)."""
    horizon_log = log.create_group(f"horizon_{horizon_count}")
    exe = min(exe_horizon, outputs_ts_targets[0].shape[0])

    meta = horizon_log.create_group("meta")
    meta.attrs["hardware_time_s"] = float(env.current_hardware_time_s)
    meta.attrs["horizon_index"] = int(horizon_count)
    meta.attrs["exe_horizon"] = int(exe)

    action_log = horizon_log.create_group("action")
    for robot_id in id_list:
        action_log.create_dataset(
            f"ts_virtual_targets_{robot_id}",
            data=outputs_ts_targets[robot_id][:exe],
        )
        action_log.create_dataset(
            f"ts_nominal_targets_{robot_id}",
            data=outputs_ts_nominal_targets[robot_id][:exe],
        )
        action_log.create_dataset(
            f"ts_stiffnesses_{robot_id}",
            data=outputs_ts_stiffnesses[robot_id][:, : 6 * exe],
        )
        if stiffness_trace is not None and robot_id in stiffness_trace:
            raw_k, floored_k = stiffness_trace[robot_id]
            write_stiffness_trace(
                action_log, robot_id, raw_k[:exe], floored_k[:exe]
            )
        report = None if vt_clamp_report is None else vt_clamp_report.get(robot_id)
        if report is not None:
            for name in (
                "vt_depth_raw_m",
                "vt_depth_clamped_m",
                "vt_lateral_raw_m",
                "vt_lateral_clamped_m",
                "vt_clamp_fired",
                "vt_accum_drift_m",
                "vt_accum_excess_m",
                "vt_accum_fired",
            ):
                if name not in report:
                    continue
                action_log.create_dataset(name, data=np.asarray(report[name])[:exe])
        if os.environ.get("UMIFT_FOLLOW_JUMP_GUARD", "").strip() == "1":
            from surface.backends.hardware.r1rel_local import follow_jump_report

            rejected, jump_deg = follow_jump_report()
            action_log.create_dataset("follow_jump_rejected", data=np.array([rejected], dtype=np.uint8))
            action_log.create_dataset("follow_jump_deg", data=np.array([jump_deg], dtype=np.float64))
    raw = None if raw_action is None else np.asarray(raw_action)
    if raw is not None and raw.ndim == 2 and raw.shape[-1] == 21:
        action_log.create_dataset("raw_action21", data=raw.astype(np.float32))
    action_log.create_dataset(
        "timestamps_s",
        data=timestamps[:exe] + action_start_time_s,
    )
    for src, name in (
        ("_mold_cmd_v", "v_par"),
        ("_mold_cmd_dn", "delta_n"),
        ("_mold_cmd_foot", "foot"),
    ):
        if src in obs_raw and obs_raw[src] is not None:
            action_log.create_dataset(name, data=np.asarray(obs_raw[src])[:exe])
    for key in ("wrench_left_0", "wrench_0"):
        if key in obs_raw:
            wrench = np.asarray(obs_raw[key][-1], dtype=np.float64).reshape(-1)
            action_log.create_dataset("wrench", data=wrench[:6])
            break

    obs_policy_group = horizon_log.create_group("obs_policy")
    obs_sampled = controller.sample_sparse_obs(obs_task["obs"])
    obs_policy, _ = controller.preprocess_policy_obs(
        obs_sampled, ignore_rgb=not log_policy_vision
    )
    vision_keys = {"rgb_0", "ultrawide_0", "depth_0"}
    for key in shape_meta["sample"]["obs"]["sparse"]:
        if key not in obs_policy:
            continue
        if not log_policy_vision and key in vision_keys:
            continue
        obs_policy_group.create_dataset(key, data=obs_policy[key])

    if scan_encoder_stats is not None:
        scan_enc_group = horizon_log.create_group("scan_encoder")
        scan_enc_group.create_dataset(
            "feature", data=np.asarray(scan_encoder_stats["feature"], dtype=np.float32)
        )
        scan_enc_group.attrs["status"] = str(scan_encoder_stats["status"])
        for k, v in ScanEncoderMonitor.log_scalars(scan_encoder_stats).items():
            scan_enc_group.attrs[k] = v

    obs_inference = horizon_log.create_group("obs_inference")
    obs_inference.attrs["hardware_time_s"] = float(env.current_hardware_time_s)
    for robot_id in id_list:
        obs_inference.create_dataset(
            f"ts_pose_fb_{robot_id}",
            data=obs_raw[f"ts_pose_fb_{robot_id}"][-1],
        )
        if log_policy_vision:
            log_raw_vision_to_obs_inference(obs_inference, obs_raw, robot_id)
    from surface.backends.hardware.cmd_base import write_live_command

    write_live_command(obs_inference)


def print_loaded_action_normalizer(policy) -> None:
    """Print the action normalizer stored in the checkpoint, and compare a pickle."""
    params = policy.sparse_normalizer.params_dict["action"]
    scale = params["scale"].detach().float().cpu().numpy().reshape(-1)
    offset = params["offset"].detach().float().cpu().numpy().reshape(-1)
    blob = np.concatenate([scale, offset]).astype(np.float64).tobytes()
    digest = hashlib.sha256(blob).hexdigest()
    print(
        f"[normalizer] ckpt action dim {scale.size} "
        f"scale[:3]={np.array2string(scale[:3], precision=4)} "
        f"offset[:3]={np.array2string(offset[:3], precision=4)} "
        f"scale_offset_sha {digest[:16]}"
    )
    expect = os.environ.get("UMIFT_ACTION_NORMALIZER", "").strip()
    expect_sha = os.environ.get("UMIFT_ACTION_NORMALIZER_SHA", "").strip()
    if scale.size == 10:
        causal = (
            Path(__file__).resolve().parents[2]
            / "surface/assets"
            / "oct_v35_h4s_r4vt_action_normalizer_minmax_causal_foot.pkl"
        )
        pinned = (
            "14308b72d55600b4359dfa67d10aedab378e42ad26f2bbcac988eed4d97a1ac2"
        )
        use_causal = not expect or not Path(expect).is_file()
        if expect and Path(expect).is_file() and causal.is_file():
            with Path(expect).open("rb") as handle:
                saved_dim = int(
                    pickle.load(handle)
                    .params_dict["action"]["scale"]
                    .detach()
                    .float()
                    .numel()
                )
            use_causal = saved_dim != 10
        if use_causal and causal.is_file():
            expect = str(causal)
            expect_sha = pinned
    if not expect:
        return
    path = Path(expect)
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    src = saved.params_dict["action"]
    file_scale = src["scale"].detach().float().cpu().numpy().reshape(-1)
    file_offset = src["offset"].detach().float().cpu().numpy().reshape(-1)
    if file_scale.size == 21 and scale.size == 27:
        # r4 pin: the pickle is the 21 shared dims. ΔR stays identity.
        match = (
            np.allclose(file_scale, scale[:21])
            and np.allclose(file_offset, offset[:21])
            and np.allclose(scale[21:], 1.0)
            and np.allclose(offset[21:], 0.0)
        )
    else:
        match = (
            file_scale.shape == scale.shape
            and np.allclose(file_scale, scale)
            and np.allclose(file_offset, offset)
        )
    sha_ok = (not expect_sha) or file_sha == expect_sha
    print(
        f"[normalizer] file {path.name} sha {file_sha} "
        f"sha_ok={sha_ok} matches_ckpt={match}"
    )


def _write_run_meta_if_requested(start_pose, pose_note, control_para, pipeline_para, mode):
    """Refresh meta.json when this process was given one run directory."""
    run_dir = os.environ.get("UMIFT_RUN_DIR", "").strip()
    if not run_dir:
        return
    from surface.backends.hardware.run_meta import write_run_meta
    from surface.field.mold_geom_train_frame import orientation_info

    orient = orientation_info()
    write_run_meta(
        run_dir,
        mode=mode,
        ckpt_path=str(pipeline_para.get("ckpt_path", "")),
        normalizer_sha=os.environ.get("UMIFT_ACTION_NORMALIZER_SHA", ""),
        start_pose=np.asarray(start_pose, dtype=np.float64).reshape(7),
        start_note=pose_note + ", right_base",
        stiffness_floor=read_press_stiffness_floor(),
        slow_down_factor=float(control_para["slow_down_factor"]),
        command=os.environ.get("UMIFT_RUN_COMMAND", ""),
        mold_geom_train_frame=bool(orient["enabled"]),
        orientation_file=orient["file"],
        orientation_sha=orient["sha"],
    )


def main():
    control_para = {
        # Training policy rate = 10 Hz; iPhone/GoPro legacy path uses 0.0167 (~60 Hz).
        "raw_time_step_s": 1.0 / 15.0,
        "slow_down_factor": 2,  # slow down policy execution by this factor
        # Stretch every obs history window (rgb/depth/pose/wrench strides) by
        # slow_down_factor so the policy sees the same DEMO-time history span it was
        # trained on. False reproduces the old behavior (windows span the training
        # wall-clock time, so motion inside them looks slow_down_factor x slower).
        "scale_obs_windows_by_slow_down": True,
        # Must be <= the loaded checkpoint's sparse_action_horizon.
        # Horizon-24 checkpoints execute 6 steps. At half speed that is
        # (6-1)*(1/15)*2 ≈ 0.67 s of wall clock between replans, so more
        # overlapping chunks vote on each pose. This dilutes a bad absolute
        # pose; it does not cap the step. A >=64-step checkpoint stays at
        # this value unless raise_exec_horizon_64_to_32 is on.
        "sparse_execution_horizon": DEFAULT_EXECUTION_HORIZON, # first step is at t=0, so this should be >1
        "raise_exec_horizon_64_to_32": DEFAULT_RAISE_EXEC_64_TO_32,
        # Zero-added-latency temporal ensembling of overlapping action chunks.
        # Lower sparse_execution_horizon with this on increases overlap/smoothing.
        "enable_ensemble_chunking": True,
        "ensemble_decay_m": 0.01,  # 0 = uniform; >0 trusts near-term steps more (exp)
        # Per-episode wall-clock cutoff (hardware time). Episode ends and
        # returns to the post-episode menu when exceeded. Default: 4 minutes.
        "max_duration_s": 8 * 60,
        "gripper_action_scale": 1000,
        "use_audio": False,
        "gripper_lookahead_steps": 0,  # how many steps to look ahead for gripper action
        "set_wrench_fb_to_zero": False,
        "set_depth_to_zero": True,  # overridden False when ffsA_depth is on
        # depth_0 = FFS depth + approach-A defect, same baseline as stringer_v4_ffsA_reviewed.
        "ffsA_depth": True,
        "ffsA_baseline_npz": "/mnt/data/umidata/ft/ffs_depth_proto/policy_inputs/stringer_v4/baseline_all.npz",
        "ffsA_frame_stride": None,
        "test_nominal_target": False,  # False to follow virtual target
        "test_nominal_target_stiffness": -1,  # -1, for a 'no force case'. 1500, for a quick test without force.
        "fix_orientation": False,
        "enable_control_log": True,
        "log_policy_vision": True,
        "pausing_mode": False,  # matplotlib debug only; independent of logging
        "device": "cuda",
        # Post-episode Keyence layup scan eval (menu option "e")
        "keyence_ws": "/home/boeing/keyence_scan_ws",
        "keyence_python": "/home/boeing/keyence_scan_ws/.venv/bin/python",
        # Reference / "low" surface PLY for compare_pointcloud_distance --low
        "layup_eval_low_ply": "/mnt/data/boeing/scans/v4_testing/merged.ply",
        # Right-arm IP for capturing episode-start joints (RTDE receive).
        "layup_eval_right_ip": "192.168.1.2",
        # Periodic mid-episode Keyence layup scan interrupts
        # (run_layup_scan_periodic). Distinct from the post-episode-only "e"
        # menu option (run_layup_scan_eval) above: this pauses/resumes the
        # LIVE control loop itself, roughly every periodic_scan_interval_s
        # seconds during an episode. Each call cold-starts run_layup_scan.py
        # (no persistent daemon) and resumes control only after the new
        # scan_heatmap_0 has been loaded, since the policy conditions on it.
        "periodic_scan_enabled": False,
        "periodic_scan_interval_s": 60.0,
        "periodic_scan_timeout_s": 90.0,
        "periodic_scan_compare_timeout_s": 30.0,
        # Show the heatmap / EE-centered crop the policy actually received next to the
        # rgb/depth popup (updated once per policy query).
        "show_scan_panel": True,
        # Hook the scan CNN and print/log per-query statistics to spot a collapsed
        # encoder (see PyriteUtility/planning_control/scan_encoder_monitor.py).
        "monitor_scan_encoder": True,
        # ---- Mold-aware / Fix B (r1,r2,r3) ----
        # When the checkpoint has robot0_mold_geom, live mold obs + Fix B decode
        # are enabled automatically. dry_run forces δn to a positive hover height.
        "mold_aware_dry_run": False,
        "mold_aware_field_npz": (
            "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
        ),
        "mold_aware_abort_on_safety": True,
        # Read only when the checkpoint action is r4vt. Ignored for r1rel.
        # Measured TCP (p_meas - x_s)·n. 20 mm is past the demo contact tail.
        "max_tcp_penetration_m": 0.020,
        # Off: abort when commanded ||x_d - x_s|| exceeds 0.10 m.
        # On: skip that check and abort when the measured TCP is 0.10 m from
        # the surface. UMIFT_ABORT_ON_MEASURED_MESH_DISTANCE=1 turns this on.
        "abort_on_measured_mesh_distance": False,
        # Hold this replan at the cap; abort if the next replan is still there.
        "wrench_hold_n": 90.0,
        # r1rel only. Flags default on inside r1rel_guards.apply. The wrench
        # cap is max_force_n. 90 N; penetration stays 35 mm.
        "r1rel_wrench_hold": True,
        "r1rel_tcp_penetration": True,
        "r1rel_max_force_n": 90.0,
        "r1rel_max_tcp_penetration_m": 0.035,
        # Per-rollout MP4s next to the control log: wrist D405 + center Orbbec.
        "record_rollout_cameras": True,
        "orbbec_v4l_device": DEFAULT_ORBBEC_V4L,
    }
    # Unset keeps the v4 paper default (FFS on). UMIFT_FFSA_DEPTH=0 is the nodepth entry.
    _ffsa = os.environ.get("UMIFT_FFSA_DEPTH", "").strip().lower()
    if _ffsa in ("0", "false", "no", "off"):
        control_para["ffsA_depth"] = False
    elif _ffsa in ("1", "true", "yes", "on"):
        control_para["ffsA_depth"] = True
    _mold_field = os.environ.get("UMIFT_MOLD_FIELD", "").strip()
    if _mold_field:
        control_para["mold_aware_field_npz"] = _mold_field
    if os.environ.get("UMIFT_LAUNCH_RESOLVED", "").strip():
        from surface.backends.hardware.launch import applied_scan_ply

        _scan_ply = applied_scan_ply()
        if _scan_ply:
            control_para["layup_eval_low_ply"] = _scan_ply
            print(f"[launch] layup_eval_low_ply={_scan_ply}", flush=True)
    if os.environ.get("UMIFT_MAX_DURATION_S", "").strip():
        control_para["max_duration_s"] = float(os.environ["UMIFT_MAX_DURATION_S"])
    # Default stays 6. --exec-horizon N sets this for one run.
    _slow_env = os.environ.get("UMIFT_SLOW_DOWN_FACTOR", "").strip()
    if _slow_env:
        _slow_v = float(_slow_env)
        if not _slow_v > 0.0:
            raise ValueError(f"UMIFT_SLOW_DOWN_FACTOR={_slow_env} must be > 0")
        control_para["slow_down_factor"] = _slow_v
    _step_wall = (
        float(control_para["raw_time_step_s"]) * float(control_para["slow_down_factor"])
    )
    print(
        f"[horizon] slow_down_factor={float(control_para['slow_down_factor']):g} "
        f"one action step is {_step_wall:.3f} s wall",
        flush=True,
    )
    _exec_env = os.environ.get("UMIFT_EXEC_HORIZON", "").strip()
    if _exec_env:
        _exec_n = int(_exec_env)
        if _exec_n < 1:
            raise ValueError(f"UMIFT_EXEC_HORIZON={_exec_n} must be >= 1")
        control_para["sparse_execution_horizon"] = _exec_n
        print(f"[horizon] sparse_execution_horizon={_exec_n} from UMIFT_EXEC_HORIZON")
    # Default stays on. UMIFT_ENSEMBLE=0 executes the latest chunk only.
    _ens_env = os.environ.get("UMIFT_ENSEMBLE", "").strip().lower()
    if _ens_env in ("0", "off", "false", "no"):
        control_para["enable_ensemble_chunking"] = False
        print("[ensemble] off (UMIFT_ENSEMBLE=0); executing the latest chunk only", flush=True)
    elif _ens_env in ("1", "on", "true", "yes"):
        control_para["enable_ensemble_chunking"] = True
    pipeline_para = {
        # Layup: D405 rgb (manip_server) + depth (pyrealsense2) + UR5e wrist FT.
        "use_layup_env": True,
        "iphone_params": {
            "socket_ip": "192.168.2.18",
            "ports": [5555],
        },
        # October stringer_v3.5 Fix B (no scan). On disk each run has one file,
        # epoch 195, which is both the latest epoch and the only train_loss.
        # Loaded below: r1. r4 is the previous contact rollout.
        #   /oct_v35_fixb/r1_world_world/epoch=0195-train_loss=0.013.ckpt
        #   /oct_v35_fixb/r4_world_fixb_tilt/epoch=0195-train_loss=0.013.ckpt
        # September scanner Fix B, if you need the old comparison:
        #   /scanner_fixb/r1_world_world/epoch=0035-train_loss=0.018.ckpt
        #   /scanner_fixb/r2_world_fixb/epoch=0035-train_loss=0.016.ckpt
        #   /scanner_fixb/r4_world_fixb_tilt/epoch=0060-train_loss=0.018.ckpt
        "ckpt_path": "/oct_v35_h4s_odom_r4vt/checkpoints/epoch=0185-train_loss=0.011.ckpt",
        # r1rel: "/oct_v35_h4s_odom_r1rel/checkpoints/latest.ckpt",
        "hardware_config_path": hardware_config_folder_path
        + "/ur5e_wrist_ft.yaml",
        "audio_device_id": [5],  # only needed for audio input
        # D405 rgb/depth ~15 Hz live vs 10 Hz training → 15/10=1.5; //= floor → 1.
        "depth_downsample_correction": 1,
        # Live wrist FT via UR RTDE at 500 Hz (ur5e_wrist_ft.yaml: rtde_frequency=500,
        # run_wrench_thread=false); scale ds to match 10 Hz training wall-clock.
        "robot_downsample_correction": 500.0 / 200.0,
        "wrench_downsample_correction": 500.0 / 28.0,
    }
    # run_rollout.sh sets this so the checkpoint can change without editing the file.
    if os.environ.get("UMIFT_CKPT_PATH"):
        pipeline_para["ckpt_path"] = os.environ["UMIFT_CKPT_PATH"]
    extrinsics = load_workcell_extrinsics()
    extrinsics_sha = hashlib.sha256(Path(extrinsics.path).read_bytes()).hexdigest()
    print(f"[frames] extrinsics: {extrinsics.path}")
    print(f"[frames] extrinsics sha256: {extrinsics_sha}")
    scan_mesh, scan_yaml = scan_reference_from_env()
    scan_mesh_txt = "off" if scan_mesh is None else str(scan_mesh)
    scan_yaml_txt = "off" if scan_yaml is None else str(scan_yaml)
    print(
        f"[caps] scan_mesh={scan_mesh_txt} scan_extrinsics={scan_yaml_txt}",
        flush=True,
    )
    if not pipeline_para["use_layup_env"]:
        control_para["raw_time_step_s"] = 0.0167
        pipeline_para["hardware_config_path"] = (
            hardware_config_folder_path + "/right_arm_coinft.yaml"
        )
        pipeline_para["depth_downsample_correction"] = 2
        pipeline_para["robot_downsample_correction"] = 1
        pipeline_para["wrench_downsample_correction"] = 1
    verbose = 1
    episode_id = 0
    layup_eval_results: List[Dict[str, Any]] = []
    layup_eval_futures: List[Future] = []
    compare_executor = ThreadPoolExecutor(
        max_workers=2, thread_name_prefix="layup-compare"
    )

    def get_real_obs_resolution(shape_meta: dict) -> Tuple[int, int]:
        out_res = None
        obs_shape_meta = shape_meta["obs"]
        for key, attr in obs_shape_meta.items():
            type = attr.get("type", "low_dim")
            shape = attr.get("shape")
            # scan_heatmap_* is typed rgb for the data pipeline but has a
            # different (H, W) than rgb_0/depth_0; exclude it here the same
            # way timm_obs_encoder_with_force._is_scan_heatmap_key does.
            if type == "rgb" and "scan_heatmap" not in key:
                co, ho, wo = shape
                if out_res is None:
                    out_res = (wo, ho)
                assert out_res == (wo, ho)
        return out_res

    def printOrNot(verbose, *args):
        if verbose >= 0:
            print(f"[Episode {episode_id}] ", *args)

    vbs_h1 = verbose + 1  # verbosity for header
    vbs_h2 = verbose  # verbosity for sub-header
    # vbs_p = verbose - 1  # verbosity for paragraph

    # load policy. A leading-slash path under PYRITE_CHECKPOINT_FOLDERS stays
    # relative to that folder. An absolute path that already exists is used as-is.
    raw_ckpt = str(pipeline_para["ckpt_path"])
    if raw_ckpt.startswith("/") and Path(raw_ckpt).is_file():
        ckpt_full_path = Path(raw_ckpt)
    else:
        ckpt_full_path = Path(checkpoint_folder_path + raw_ckpt)
    print("Loading policy: ", ckpt_full_path)
    from surface.backends.hardware.launch import file_sha256

    _hash_t0 = time.perf_counter()
    _ckpt_sha = file_sha256(ckpt_full_path)
    _hash_s = time.perf_counter() - _hash_t0
    _ckpt_mtime = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(ckpt_full_path.stat().st_mtime)
    )
    print(f"[ckpt] sha256={_ckpt_sha} mtime={_ckpt_mtime} hash_s={_hash_s:.2f}")
    print(f"[rollout] max_duration_s={control_para['max_duration_s']}")
    device = torch.device(control_para["device"])
    policy, shape_meta = load_policy(str(ckpt_full_path), device)
    print_loaded_action_normalizer(policy)

    # Mold-aware / Fix B: detect run type from checkpoint task name.
    mold_runtime = None
    _mold_train_frame = False
    mold_run_type = "none"
    bench_lift_m = 0.0
    r4vt = False
    r4_jump_guard = None
    _task_name = ""
    _dataset_path_cfg = ""
    try:
        _payload = torch.load(
            open(ckpt_full_path, "rb"), map_location="cpu", pickle_module=dill
        )
        _task_name = str(getattr(_payload["cfg"].task, "name", ""))
        _dataset_path_cfg = str(
            getattr(_payload["cfg"].task, "dataset_path", "") or ""
        )
        _follow_cfg = str(
            getattr(getattr(_payload["cfg"].task, "dataset", None), "follow_path", "")
            or ""
        )
        if "V4-FIELD-SMOOTH" in _task_name or "v4_follow_frames_smooth" in _follow_cfg:
            os.environ["UMIFT_V4_FIELD_CAUSAL"] = "1"
            print(
                "[follow] causal lookup on: 50 ms lag, next rgb already in the buffer"
            )
    except Exception as exc:
        print_red(f"[mold] could not read task name from ckpt ({exc}); mold_aware off")
        _task_name = ""
        _dataset_path_cfg = ""
    # Mold field + FixB labels live in the fixture frame. Live RTDE tip is
    # right_base; keep T_fixture_from_right_base for mold obs/decode.
    mold_T_fixture_from_base: Optional[np.ndarray] = None
    if "robot0_mold_geom" in shape_meta["obs"]:
        from surface.backends.hardware.mold_aware_runtime import (
            FixBActionEnsembler,
            MoldAwareRuntime,
            camera_table_from_flange,
            fixb_decode_dt,
            infer_run_type,
            r4_safety_limits,
            read_bench_dn_floor_m,
        )

        mold_run_type = infer_run_type(_task_name, shape_meta)
        r4vt = mold_run_type == "r4_world_fixb_tilt"
        abort_measured = bool(control_para["abort_on_measured_mesh_distance"])
        env_abort = os.environ.get("UMIFT_ABORT_ON_MEASURED_MESH_DISTANCE")
        if env_abort is not None and env_abort.strip() != "":
            abort_measured = env_abort.strip().lower() in ("1", "true", "yes")
        delta_n_floor = False
        env_floor = os.environ.get("UMIFT_ENABLE_DELTA_N_FLOOR")
        if env_floor is not None and env_floor.strip() != "":
            delta_n_floor = env_floor.strip().lower() in ("1", "true", "yes")
        bench_dn_floor_m = read_bench_dn_floor_m()
        env_lift = os.environ.get("UMIFT_BENCH_LIFT_M")
        if env_lift is not None and env_lift.strip() != "":
            bench_lift_m = float(env_lift)
        r4_limits = (
            r4_safety_limits(
                max_tcp_penetration_m=float(control_para["max_tcp_penetration_m"]),
                wrench_hold_n=float(control_para["wrench_hold_n"]),
                abort_on_measured_mesh_distance=abort_measured,
                enable_delta_n_floor=delta_n_floor,
                max_press_depth_m=-bench_dn_floor_m,
            )
            if r4vt
            else None
        )
        mold_runtime = MoldAwareRuntime.from_assets(
            run_type=mold_run_type,
            field_path=Path(control_para["mold_aware_field_npz"]),
            dry_run=bool(control_para["mold_aware_dry_run"]),
            limits=r4_limits,
        )
        mold_T_fixture_from_base = load_workcell_extrinsics().T_fixture_from_right_base
        _cam_n, _cam_off, _cam_base_y = camera_table_from_flange(
            Path(control_para["mold_aware_field_npz"]), mold_T_fixture_from_base
        )
        mold_runtime.set_table_plane(_cam_n, _cam_off)
        # Depth stays at set_depth_to_zero (default True). These policies have a
        # depth input, but inference feeds zeros and does not open the depth stream.
        control_para["periodic_scan_enabled"] = False
        control_para["show_scan_panel"] = False
        control_para["monitor_scan_encoder"] = False
        print(
            f"[mold] enabled run_type={mold_run_type} dry_run={mold_runtime.dry_run} "
            f"field={control_para['mold_aware_field_npz']}"
        )
        if _vt_clamp_applies(mold_runtime, r4vt, mold_run_type):
            from surface.backends.hardware.mold_aware_runtime import (
                vt_accum_limit_m,
                vt_clamp_limits_m,
                vt_demo_path,
                vt_lateral_mode,
                vt_max_hover_m,
            )

            _depth_m, _lateral_m = vt_clamp_limits_m()
            _hover = vt_max_hover_m()
            _hover_txt = "" if _hover is None else f" hover={_hover * 1000:.1f} mm"
            if vt_lateral_mode() == "accum":
                _step = os.environ.get("UMIFT_VT_MAX_LATERAL_MM", "").strip()
                _demo = vt_demo_path()
                print(
                    f"[vt-clamp] on depth={_depth_m * 1000:.1f} mm "
                    f"lateral={'off' if _step == '' else _step + ' mm'} "
                    f"mode=accum accum={vt_accum_limit_m() * 1000:.1f} mm "
                    f"{'demo=' + _demo if _demo else 'lowpass=2s'}"
                    f"{_hover_txt}",
                    flush=True,
                )
            else:
                print(
                    f"[vt-clamp] on depth={_depth_m * 1000:.1f} mm "
                    f"lateral={_lateral_m * 1000:.1f} mm{_hover_txt}"
                )
        if os.environ.get("UMIFT_FOLLOW_JUMP_GUARD", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            print(
                "[follow-jump] on max_step="
                f"{os.environ.get('UMIFT_FOLLOW_MAX_STEP_DEG', '10')} deg hop=15 mm"
            )
        _side = Path(control_para["mold_aware_field_npz"]).with_name(
            "fixb_smooth_frames.npz"
        )
        _field = mold_runtime.field
        print(
            f"[mold] field_class={type(_field).__name__} "
            f"orientation_z_inward={bool(getattr(_field, 'orientation_z_inward', False))} "
            f"sidecar={_side} exists={_side.is_file()}"
        )
        from surface.field.mold_geom_train_frame import enabled as _train_frame_enabled
        from surface.field.mold_geom_train_frame import orientation_info

        _train_info = orientation_info()
        _mold_train_frame = bool(_train_frame_enabled())
        print(
            f"[mold] train_frame={'on' if _mold_train_frame else 'off'} "
            f"orientation={_train_info['file']} sha={_train_info['sha']}"
        )
        if r4vt:
            from surface.backends.hardware.jump_guard import MAX_CONSECUTIVE_HOLDS, MAX_STEP_DEG, MAX_STEP_MM, TargetJumpGuard

            r4_jump_guard = TargetJumpGuard()
            from surface.labels.fixb_tcp_track import GATE_M
            from surface.backends.hardware.mold_aware_runtime import (
                CAM_TABLE_MARGIN_M,
                HOP_HOLD_LIMIT,
                ORI_LABEL_HOLD_DEG,
                RD_SLEW_AFTER_RAMP_DEG,
                VT_RAMP_S,
            )

            print(
                f"[mold] first-step limits: rd_slew="
                f"{mold_runtime.limits.enable_rd_slew} "
                f"{mold_runtime.limits.max_rd_slew_deg:.0f} deg/step for {VT_RAMP_S:.0f}s "
                f"then {RD_SLEW_AFTER_RAMP_DEG:.0f} deg/step, "
                f"start foot=mesh closest point, "
                f"every step=label tracker within {GATE_M * 1000:.0f} mm, "
                f"press-axis re-anchor after {HOP_HOLD_LIMIT} rejects, "
                f"camera table=flange edge at base Y {_cam_base_y * 1000:.1f} mm, "
                f"camera margin={CAM_TABLE_MARGIN_M * 1000:.0f} mm, "
                f"replay orientation hold={ORI_LABEL_HOLD_DEG:.0f} deg, "
                f"mesh limit={mold_runtime.limits.max_distance_from_mesh_m * 1000:.0f} mm, "
                f"foot step=label tracker, "
                f"face_hold="
                f"{'off' if getattr(_field, 'orientation_z_inward', False) else 'on'}, "
                f"vt_ramp={VT_RAMP_S:.0f} s, "
                f"max_step_hold={mold_runtime.limits.max_step_m * 1000:.0f} mm"
            )
            print(
                f"[mold] r4vt action blend, "
                f"dn_floor={mold_runtime.limits.enable_delta_n_floor} "
                f"at {bench_dn_floor_m * 1e3:.0f} mm "
                f"tcp_penetration_m={mold_runtime.limits.max_tcp_penetration_m} "
                f"wrench_hold_n={mold_runtime.limits.wrench_hold_n} "
                f"abort_on_measured_mesh_distance="
                f"{mold_runtime.limits.abort_on_measured_mesh_distance} "
                f"bench_lift_m={bench_lift_m}"
            )
            print(
                f"[jump-guard] step limit {MAX_STEP_MM:.2f} mm, {MAX_STEP_DEG:.2f} deg "
                f"(1.5 x commanded-target p99.9 on episodes 0 and 9, frame flips excluded). "
                f"Abort after {MAX_CONSECUTIVE_HOLDS} holds in a row."
            )
        print(
            f"[mold] set_depth_to_zero={control_para['set_depth_to_zero']}, "
            "periodic_scan_enabled=False; "
            "mold obs/decode use fixture frame via workcell extrinsics"
        )
    else:
        print("[mold] checkpoint has no robot0_mold_geom; mold_aware off")

    # image size
    (image_width, image_height) = get_real_obs_resolution(shape_meta)

    vision_key = []
    has_rgb = "rgb_0" in shape_meta["sample"]["obs"]["sparse"]
    has_ultrawide_rgb = "ultrawide_0" in shape_meta["sample"]["obs"]["sparse"]
    has_depth = "depth_0" in shape_meta["sample"]["obs"]["sparse"]

    if has_rgb:
        vision_key.append("rgb_0")
    if has_ultrawide_rgb:
        vision_key.append("ultrawide_0")
    if has_depth:
        vision_key.append("depth_0")

    # Validate vision modality constraints
    if has_rgb == 0 and has_ultrawide_rgb == 0:
        raise ValueError(
            "Either 'rgb_0' or 'ultrawide_0' must be present in shape_meta."
        )
    if len(vision_key) > 2:
        raise ValueError("More than two vision modalities present in shape_meta.")

    # Drop unused camera streams from shape_meta.raw (e.g. ultrawide when only
    # rgb_0 is active). Do NOT drop scan_heatmap_*: it is typed rgb for the data
    # pipeline but is not a camera stream, and MPC still samples it from
    # shape_meta.sample.obs.sparse via raw_to_obs_inference.
    from omegaconf import OmegaConf

    OmegaConf.set_struct(shape_meta["raw"], False)
    valid_camera_keys = set(vision_key)
    raw_vision_keys = [
        k for k, v in shape_meta["raw"].items() if v.get("type") == "rgb"
    ]
    for key in raw_vision_keys:
        if "scan_heatmap" in key:
            continue
        if key not in valid_camera_keys:
            print(f"Removing unused camera key from raw: {key}")
            del shape_meta["raw"][key]
    OmegaConf.set_struct(shape_meta["raw"], True)

    print(f"Vision Keys for id:0 in this shape meta: {vision_key}")

    # Both rgb and ultrawide stream at 60Hz, so we'll just use either one. rgb, if it exists.
    rgb_key = next(k for k in vision_key if k in ["rgb_0", "ultrawide_0"])

    # Obs history windows are in demo time; the robot runs slow_down_factor x slower.
    if control_para["scale_obs_windows_by_slow_down"]:
        OmegaConf.set_struct(shape_meta["sample"]["obs"]["sparse"], False)
        for key, (old_ds, new_ds) in scale_obs_windows_by_slow_down(
            shape_meta["sample"]["obs"]["sparse"], control_para["slow_down_factor"]
        ).items():
            print(
                f"[slow_down] {key} down_sample_steps: {old_ds} -> {new_ds} "
                f"(x{control_para['slow_down_factor']})"
            )

    # ultrawide also streams at 60Hz so no mapping is needed during inference. Just use the same downsampling and horizon.
    rgb_query_size = (
        shape_meta["sample"]["obs"]["sparse"][rgb_key]["horizon"] - 1
    ) * shape_meta["sample"]["obs"]["sparse"][rgb_key]["down_sample_steps"] + 1

    # Depth: live D405 ~15 Hz; shape_meta ds/h are for 10 Hz training. Floor-correction via //=.
    # Correction for depth downsampling
    if "depth_0" in shape_meta["sample"]["obs"]["sparse"]:
        shape_meta["sample"]["obs"]["sparse"]["depth_0"]["down_sample_steps"] //= (
            pipeline_para["depth_downsample_correction"]
        )

        depth_query_size = (
            shape_meta["sample"]["obs"]["sparse"]["depth_0"]["horizon"] - 1
        ) * shape_meta["sample"]["obs"]["sparse"]["depth_0"]["down_sample_steps"] + 1

        depth_clip = shape_meta["obs"]["depth_0"]["clip"]
    else:
        depth_query_size = None

    # Layup: scale down_sample_steps so MPC striding on ~500 Hz RTDE (pose + wrist FT)
    # buffers matches 10 Hz training wall-clock (ds=1 on 10 Hz zarr).
    if pipeline_para["use_layup_env"]:
        OmegaConf.set_struct(shape_meta["sample"]["obs"]["sparse"], False)
        robot_corr = pipeline_para["robot_downsample_correction"]
        for robot_key in (
            "robot0_eef_pos",
            "robot0_eef_rot_axis_angle",
            "robot0_abs_eef_pos",
            "robot0_abs_eef_rot_axis_angle",
            "robot0_mold_geom",
            "robot0_mold_curv",
        ):
            if robot_key in shape_meta["sample"]["obs"]["sparse"]:
                ds = int(
                    shape_meta["sample"]["obs"]["sparse"][robot_key][
                        "down_sample_steps"
                    ]
                )
                new_ds = max(1, round(ds * robot_corr))
                shape_meta["sample"]["obs"]["sparse"][robot_key][
                    "down_sample_steps"
                ] = new_ds
                print(
                    f"[layup] {robot_key} down_sample_steps: {ds} -> {new_ds} "
                    f"(x{robot_corr:.2f})"
                )
        wrench_corr = pipeline_para["wrench_downsample_correction"]
        for wrench_key in ("robot0_eef_wrench_left", "robot0_eef_wrench_right"):
            if wrench_key in shape_meta["sample"]["obs"]["sparse"]:
                ds = int(
                    shape_meta["sample"]["obs"]["sparse"][wrench_key][
                        "down_sample_steps"
                    ]
                )
                new_ds = max(1, round(ds * wrench_corr))
                shape_meta["sample"]["obs"]["sparse"][wrench_key][
                    "down_sample_steps"
                ] = new_ds
                print(
                    f"[layup] {wrench_key} down_sample_steps: {ds} -> {new_ds} "
                    f"(x{wrench_corr:.2f})"
                )

    from surface.backends.hardware.mold_aware_runtime import align_obs_slack_samples

    _align_slack = align_obs_slack_samples()
    ts_pose_query_size = (
        shape_meta["sample"]["obs"]["sparse"]["robot0_eef_pos"]["horizon"] - 1
    ) * shape_meta["sample"]["obs"]["sparse"]["robot0_eef_pos"]["down_sample_steps"] + 1
    ts_pose_query_size += _align_slack

    if "robot0_eef_wrench_left" in shape_meta["sample"]["obs"]["sparse"]:
        wrench_query_size = (
            shape_meta["sample"]["obs"]["sparse"]["robot0_eef_wrench_left"]["horizon"]
            - 1
        ) * shape_meta["sample"]["obs"]["sparse"]["robot0_eef_wrench_left"][
            "down_sample_steps"
        ] + 1
        wrench_query_size += _align_slack
    else:
        wrench_query_size = 0

    if "robot0_gripper" in shape_meta["sample"]["obs"]["sparse"]:
        eoat_query_size = (
            shape_meta["sample"]["obs"]["sparse"]["robot0_gripper"]["horizon"] - 1
        ) * shape_meta["sample"]["obs"]["sparse"]["robot0_gripper"][
            "down_sample_steps"
        ] + 1
    else:
        eoat_query_size = 0

    query_sizes_sparse = {
        "rgb": rgb_query_size,
        "depth": depth_query_size,
        "ts_pose_fb": ts_pose_query_size,
        "wrench": wrench_query_size,
        "eoat": eoat_query_size,
    }

    if "mic_0" in shape_meta["sample"]["obs"]["sparse"]:
        mic_query_size = (
            shape_meta["sample"]["obs"]["sparse"]["mic_0"]["horizon"] - 1
        ) * shape_meta["sample"]["obs"]["sparse"]["mic_0"]["down_sample_steps"] + 1
        query_sizes_sparse["mic"] = mic_query_size

    query_sizes = {
        "sparse": query_sizes_sparse,
    }

    # The ManipServer ring buffers must hold the (possibly slow-down-stretched) windows.
    with open(pipeline_para["hardware_config_path"]) as _f:
        _hw = yaml.safe_load(_f)
    for _name, _buf_key in (
        ("ts_pose_fb", "robot_buffer_size"),
        ("wrench", "wrench_buffer_size"),
        ("rgb", "rgb_buffer_size"),
    ):
        _need = query_sizes_sparse.get(_name)
        _have = _hw.get(_buf_key)
        if _need and _have and _need > _have:
            raise ValueError(
                f"Obs window for '{_name}' needs {_need} samples but "
                f"{_buf_key}={_have} in {pipeline_para['hardware_config_path']}. "
                "Raise the buffer, or set control_para['scale_obs_windows_by_slow_down']=False."
            )

    if (
        control_para["test_nominal_target"]
        and control_para["test_nominal_target_stiffness"] < 0
    ):
        n_af = 0
    else:
        n_af = 3

    audio_params = None
    if control_para["use_audio"]:
        audio_params = {
            "audio_device_id": pipeline_para["audio_device_id"],
        }

    use_ffsA = bool(control_para.get("ffsA_depth", False))
    if use_ffsA:
        if depth_query_size is None:
            raise ValueError("ffsA_depth=True but the checkpoint has no depth_0 input")
        if not control_para.get("ffsA_baseline_npz"):
            raise ValueError("ffsA_depth=True needs control_para['ffsA_baseline_npz']")
        if not pipeline_para["use_layup_env"]:
            raise ValueError("ffsA_depth needs the layup env (pyrealsense2 D405)")
        if control_para["set_depth_to_zero"]:
            control_para["set_depth_to_zero"] = False
            print("[ffsA] set_depth_to_zero overridden -> False")
        print(f"[ffsA] depth_0 = FFS depth + approach-A defect; baseline {control_para['ffsA_baseline_npz']}")
    if pipeline_para["use_layup_env"]:
        realsense_serial = resolve_realsense_serial(
            pipeline_para["hardware_config_path"]
        )
        print(
            f"[layup] pyrealsense2 D405 serial: "
            f"{realsense_serial or '(first connected device)'}"
        )
        env = ManipServerLayupEnv(
            camera_res_hw=(image_height, image_width),
            hardware_config_path=pipeline_para["hardware_config_path"],
            query_sizes=query_sizes,
            compliant_dimensionality=n_af,
            depth_clip=depth_clip if depth_query_size is not None else 0.5,
            vision_key=vision_key,
            realsense_serial=realsense_serial,
            capture_depth=not bool(control_para["set_depth_to_zero"]),
            ffsA_depth=use_ffsA,
        )
    else:
        env = ManipServerUMIFTEnv(
            camera_res_hw=(image_height, image_width),
            hardware_config_path=pipeline_para["hardware_config_path"],
            query_sizes=query_sizes,
            audio_params=audio_params,
            compliant_dimensionality=n_af,
            iphone_params=pipeline_para["iphone_params"],
            vision_key=vision_key,
        )

    env.reset()

    ffsA_source = None
    if use_ffsA:
        from PyriteEnvSuites.envs.task.ffsA_obs import FfsAConfig, FfsADepthSource

        stride = control_para.get("ffsA_frame_stride") or int(round(3 * control_para["slow_down_factor"]))
        ffsA_source = FfsADepthSource(
            FfsAConfig(baseline_npz=str(control_para["ffsA_baseline_npz"]), frame_stride=int(stride)),
            stream_info=env.get_d405_stream_info(),
            T_fixture_from_right_base=load_workcell_extrinsics().T_fixture_from_right_base,
            pose_at=env.get_tcp_pose_at,
            server_now_s=lambda: env.current_hardware_time_s,
        )
        ffsA_source.start()
        env.attach_ffsA_source(ffsA_source)
        if not ffsA_source.wait_first_result(timeout_s=60.0):
            raise RuntimeError(
                f"[ffsA] no result within 60 s: {ffsA_source.summary()} (log {ffsA_source.log_path})"
            )
        print(ffsA_source.summary())

    # Periodic mid-episode scan interrupts (see
    # control_para["periodic_scan_*"] above). run_layup_scan_periodic() is
    # called directly from the main loop below -- no persistent
    # daemon/controller object to construct or tear down per episode.
    # A checkpoint trained with task=umift_ss_v2_no_scan has no scan_heatmap
    # input; do not pause the robot for scans that policy will never see.
    policy_uses_scan = any(
        "scan_heatmap" in key for key in shape_meta["sample"]["obs"]["sparse"]
    )
    periodic_scan_enabled = (
        bool(control_para.get("periodic_scan_enabled", False)) and policy_uses_scan
    )
    if control_para.get("periodic_scan_enabled", False) and not policy_uses_scan:
        print(
            "[layup] periodic scans off: this checkpoint has no scan_heatmap input"
        )
    next_scan_id = 0

    p_timestep_s = control_para["raw_time_step_s"]

    sparse_action_down_sample_steps = shape_meta["sample"]["action"]["sparse"][
        "down_sample_steps"
    ]
    sparse_action_horizon = int(shape_meta["sample"]["action"]["sparse"]["horizon"])
    exec_h_cfg = int(control_para["sparse_execution_horizon"])
    exec_h_resolved = resolve_execution_horizon(
        exec_h_cfg,
        sparse_action_horizon,
        bool(control_para["raise_exec_horizon_64_to_32"]),
    )
    if exec_h_resolved != exec_h_cfg:
        control_para["sparse_execution_horizon"] = exec_h_resolved
        print(
            f"[horizon] action chunk {sparse_action_horizon}: "
            f"sparse_execution_horizon {exec_h_cfg} -> {exec_h_resolved}"
        )
    # sparse_action_horizon_s = (
    #     sparse_action_horizon * sparse_action_down_sample_steps * p_timestep_s
    # )
    sparse_execution_horizon = (
        sparse_action_down_sample_steps * control_para["sparse_execution_horizon"]
    )
    sparse_action_timesteps_s = (
        np.arange(0, sparse_action_horizon)
        * sparse_action_down_sample_steps
        * p_timestep_s
        * control_para["slow_down_factor"]
    )
    _sparse = shape_meta["sample"]["obs"]["sparse"]
    _rgb_meta = _sparse[rgb_key]
    _wrench_meta = _sparse.get("robot0_eef_wrench_left", {"horizon": 1, "down_sample_steps": 1})
    _step_wall_s = (
        sparse_action_down_sample_steps
        * p_timestep_s
        * control_para["slow_down_factor"]
    )
    horizon_banner = format_horizon_banner(
        rgb_horizon=int(_rgb_meta["horizon"]),
        rgb_ds=int(_rgb_meta["down_sample_steps"]),
        wrench_horizon=int(_wrench_meta["horizon"]),
        wrench_ds_live=int(_wrench_meta["down_sample_steps"]),
        wrench_hz=500.0,
        action_horizon=int(sparse_action_horizon),
        action_executed=int(control_para["sparse_execution_horizon"]),
        step_wall_s=float(_step_wall_s),
        slow_down=float(control_para["slow_down_factor"]),
        depth_zeroed=bool(control_para["set_depth_to_zero"]),
        camera_hz=CAMERA_HZ,
    )
    print(horizon_banner)
    print(
        f"[rollout-log] appending each episode to "
        f"{control_log_folder_path}/rollout_log.jsonl"
    )

    action_type = None
    id_list = [0]
    if shape_meta["action"]["shape"][0] == 9:
        action_type = "pose9"
        id_list = [0]
        action_to_trajectory = ts_to_js_traj
    elif (
        shape_meta["action"]["shape"][0] == 10
        and "robot0_mold_geom" in shape_meta.get("obs", {})
    ):
        # Causal-foot 10-d. The MPC expands it to 27 before decode.
        action_type = "pose9pose9s1a2"
        id_list = [0]
        action_to_trajectory = pose9pose9s1a2_to_traj
    elif shape_meta["action"]["shape"][0] == 10:
        action_type = "pose9g1"
        id_list = [0]
        action_to_trajectory = pose9g1_to_traj
    elif shape_meta["action"]["shape"][0] in (21, 27):
        # 27 is r4: action21 plus ΔR rot6d. Decode uses the raw tail; this
        # type only builds the SE3/stiffness/gripper schedule.
        action_type = "pose9pose9s1a2"
        id_list = [0]
        action_to_trajectory = pose9pose9s1a2_to_traj
    elif shape_meta["action"]["shape"][0] in (42, 54):
        action_type = "pose9pose9s1a2"
        id_list = [0, 1]
        action_to_trajectory = pose9pose9s1a2_to_traj
    else:
        raise RuntimeError("unsupported")

    printOrNot(vbs_h2, "Creating MPC.")
    _r1rel_on = os.environ.get("UMIFT_R1REL_LOCAL") == "1"
    _v4_on = os.environ.get("UMIFT_V4_FIELD", "").strip().lower() in ("1", "true", "yes", "on")
    if _r1rel_on and _v4_on:
        raise RuntimeError("UMIFT_R1REL_LOCAL and UMIFT_V4_FIELD are both set; not sending")
    if _r1rel_on:
        from surface.backends.hardware.r1rel_local import install_postprocess

        install_postprocess()
        if mold_runtime is not None:
            from surface.backends.hardware.r1rel_guards import apply as apply_r1rel_guards

            apply_r1rel_guards(mold_runtime, control_para)
    if _v4_on:
        from surface.backends.hardware.v4_field_runtime import install_postprocess as _v4_install

        _v4_install()
    controller = ModelPredictiveController(
        shape_meta=shape_meta,
        id_list=id_list,
        policy=policy,
        action_to_trajectory=action_to_trajectory,
        execution_horizon=sparse_execution_horizon,
        fix_orientation=control_para["fix_orientation"],
    )
    if _r1rel_on:
        from surface.backends.hardware.r1rel_local import action21_postprocess_local

        if controller.action_postprocess is not action21_postprocess_local:
            raise RuntimeError(
                "UMIFT_R1REL_LOCAL=1 but the controller bound the TCP postprocess; not sending"
            )
        print("[r1rel] controller bound action21_postprocess_local")
    if _v4_on:
        from surface.backends.hardware.v4_field_runtime import action21_postprocess_v4, causal_lookup_on

        if controller.action_postprocess is not action21_postprocess_v4:
            raise RuntimeError(
                "UMIFT_V4_FIELD=1 but the controller bound a different postprocess; not sending"
            )
        if "V4-FIELD-SMOOTH" in _task_name and not causal_lookup_on():
            raise RuntimeError(
                "v4_field_smooth checkpoint but UMIFT_V4_FIELD_CAUSAL is off; not sending"
            )
        print(
            "[v4] controller bound action21_postprocess_v4"
            f" causal={int(causal_lookup_on())}"
            f" field={os.environ.get('UMIFT_V4_FIELD_NPZ', '')}",
            flush=True,
        )
    controller.set_time_offset(env.current_hardware_time_s)

    # Policies trained with absolute poses and/or the EE-centered scan crop work in the
    # fixture frame (origin at tag0). Live RTDE poses are in the right-arm base frame,
    # so hand the controller the base->fixture transform from the workcell extrinsics
    # (override the file with $UMIFT_WORKCELL_EXTRINSICS after moving the part).
    pose_frames = pose_frames_cfg(shape_meta)
    relative_action = pose_frames["action"] == "relative"
    if shape_meta_needs_fixture_frame(shape_meta):
        extrinsics = load_workcell_extrinsics()
        controller.SE3_fixture_from_world = extrinsics.T_fixture_from_right_base
        print(
            "[frames] policy uses fixture-frame poses; extrinsics:",
            extrinsics.path,
            "\nT_fixture_from_right_base =\n",
            controller.SE3_fixture_from_world,
        )
    print(
        f"[frames] pose_frames obs={pose_frames['obs']} action={pose_frames['action']} "
        f"sparse_execution_horizon={control_para['sparse_execution_horizon']}"
    )
    pose_action = mold_run_type not in (
        "r2_world_fixb",
        "r3_surface_fixb",
        "r4_world_fixb_tilt",
    )
    if relative_action:
        print(
            "[frames] relative action: action21_postprocess is current_TCP @ delta "
            "(not fixture-absolute)."
        )
    if pose_action:
        print(
            f"[frames] first-pose gate {FIRST_POSE_GATE_M * 1000:.0f} mm / "
            f"{FIRST_POSE_GATE_DEG:.0f} deg is on "
            f"({pose_frames['action']} pose action)."
        )

    # Diagnostics for the scan CNN branch (hooks only read tensors).
    scan_monitor: Optional[ScanEncoderMonitor] = None
    if control_para["monitor_scan_encoder"]:
        scan_monitor = ScanEncoderMonitor(policy)
        if not scan_monitor.enabled:
            scan_monitor = None
    scan_is_cropped = scan_crop_cfg(shape_meta) is not None
    show_scan_panel = bool(control_para["show_scan_panel"]) and (
        "scan_heatmap_0" in shape_meta["sample"]["obs"]["sparse"]
    )

    # timestep_idx = 0
    # stiffness = None
    episode_initial_time_s = env.current_hardware_time_s
    execution_duration_s = (
        (control_para["sparse_execution_horizon"] - 1)
        * sparse_action_down_sample_steps
        * p_timestep_s
        * control_para["slow_down_factor"]
    )
    stiffness_floor = read_press_stiffness_floor()
    if stiffness_floor is None:
        print("[stiffness] press-axis floor off")
    else:
        print(f"[stiffness] press-axis floor {stiffness_floor:.0f} N/m")
    from surface.backends.hardware.mold_aware_runtime import (
        hist_stiffness_enabled,
        press_stiffness_limit,
        tangential_stiffness_n_per_m,
    )

    if hist_stiffness_enabled():
        from surface.backends.hardware.mold_aware_runtime import vt_clamp_enabled

        clamp_note = (
            "; a fired VT clamp rebuilds this same matrix"
            if vt_clamp_enabled()
            else ""
        )
        _k_max = press_stiffness_limit()
        print(
            "[stiffness] hist rebuild on: tangential "
            f"{tangential_stiffness_n_per_m():.0f} N/m, "
            f"press max {_k_max if _k_max is not None else 'off'} N/m, "
            "rot [100, 20, 20] Nm/rad, axis from the blended target"
            f"{clamp_note}"
        )
    else:
        print("[stiffness] hist rebuild off")
    _print_caps(
        control_para,
        r4vt,
        str(control_para["mold_aware_field_npz"]) if mold_runtime is not None else None,
        load_workcell_extrinsics().path if mold_runtime is not None else None,
    )
    printOrNot(vbs_h2, "Starting main loop.")
    r4_action_ensembler = (
        FixBActionEnsembler(
            decay_m=float(control_para.get("ensemble_decay_m", 0.01))
        )
        if r4vt
        else None
    )
    r4_pose_ensemblers = None
    from surface.labels.dn_bias import millimeters as _dn_bias_mm
    from surface.field.tcp_offset import millimeters as _tcp_offset_mm
    from surface.field.tcp_offset import shift_pose7 as _shift_pose7

    tcp_offset_mm = _tcp_offset_mm()
    dn_bias_mm = _dn_bias_mm()

    printOrNot(vbs_h2, "Calibrating robot wrench.")
    env.calibrate_robot_wrench(NSamples=100)
    time.sleep(2)
    obs = env.get_observation_from_buffer()
    w = np.mean(obs["wrench_left_0"][-100:], axis=0)  # or wrench_left_0 in layup
    print("wrench: ", w)

    if control_para["pausing_mode"]:
        plt.ion()  # to run GUI event loop
        fig = plt.figure()
        ax = plt.axes(projection="3d")
        # x = np.linspace(-0.02, 0.2, 20)
        # y = np.linspace(-0.1, 0.1, 20)
        # z = np.linspace(-0.1, 0.1, 20)
        ax.set_title("Target and virtual target")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        plt.show()
        flush_matplotlib_figure(fig)

    horizon_count = 0
    log = None

    # plot the rgb/depth stream, confirm it is correct
    time.sleep(2)

    while True:
        obs_raw = env.get_observation_from_buffer()

        images_to_stack = []
        for key in vision_key:
            im = obs_raw[key][-1]

            if key == "depth_0":
                # Normalize float16 depth to uint8 for display
                depth_raw = im.squeeze()  # (H, W) if needed
                depth_norm = depth_raw / depth_clip  # Normalize to [0, 1]
                im = (depth_norm * 255).astype(np.uint8)
                # im = np.repeat(depth_uint8[:, :, np.newaxis], 3, axis=2)
            else:
                # Convert RGB to BGR for OpenCV
                im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)

            images_to_stack.append(im)

        cv2.imshow("image", stack_for_display(images_to_stack))

        key = cv2.waitKey(10)
        if key == ord("q"):
            break

    cv2.destroyAllWindows()

    ts_pose_initial = []
    for id in id_list:
        ts_pose_initial.append(obs_raw[f"ts_pose_fb_{id}"][-1])
    # Joints at the same moment — used by layup scan to restore right arm via
    # RTDE moveJ (avoids ManipServer zone/incremental limits around right_park).
    right_start_joints: Optional[List[float]] = None
    try:
        right_start_joints = read_robot_joints_via_rtde(
            Path(control_para["keyence_python"]),
            str(control_para["layup_eval_right_ip"]),
        )
        print(
            "[layup-eval] Captured right start joints: "
            + ",".join(f"{q:.4f}" for q in right_start_joints)
        )
    except Exception as exc:
        print(
            f"[layup-eval] WARNING: could not capture right start joints ({exc}). "
            "Menu option 'e' will be unavailable until restart."
        )
    dataset_start_zarr, dataset_start_note = dataset_zarr_for_option_d(
        _dataset_path_cfg, _task_name, r4vt=r4vt
    )
    if dataset_start_zarr is None:
        print(
            "[dataset-start] option d is unavailable "
            f"(task={_task_name!r}, cfg path={_dataset_path_cfg!r})."
            + (f" {dataset_start_note}" if dataset_start_note else "")
        )
    else:
        note = f" ({dataset_start_note})" if dataset_start_note else ""
        print(f"[dataset-start] option d uses {dataset_start_zarr}{note}")

    gt_replay = None
    replay_ep = os.environ.get("UMIFT_REPLAY_EPISODE", "").strip()
    if replay_ep:
        from surface.backends.hardware.gt_replay import GtReplay

        gt_arm = "r4vt" if r4vt else "r1rel"
        gt_replay = GtReplay(
            arm=gt_arm,
            episode=int(replay_ep),
            exec_h=int(control_para["sparse_execution_horizon"]),
            normalizer=policy.sparse_normalizer["action"],
        )
        control_para["enable_control_log"] = True
        control_para["log_policy_vision"] = True
        control_para["record_rollout_cameras"] = True
        print(
            f"[gt-replay] {gt_arm} episode {gt_replay.episode}: "
            f"{len(gt_replay.actions)} label chunks, "
            f"H={gt_replay.exec_h}, no policy call"
        )
        if os.environ.get("UMIFT_POLICY_START_EPISODE", "").strip():
            raise RuntimeError(
                "UMIFT_POLICY_START_EPISODE is for policy rollouts. "
                "Unset it for a GT replay."
            )

    raw_pose = None
    if os.environ.get("UMIFT_RAW_POSE_REPLAY", "").strip():
        if gt_replay is not None:
            raise RuntimeError("UMIFT_RAW_POSE_REPLAY cannot be combined with a label replay.")
        from surface.policy.raw_pose_mode import from_env as _raw_from_env

        raw_pose = _raw_from_env(
            int(control_para["sparse_execution_horizon"]),
            mold_T_fixture_from_base,
        )
        control_para["enable_control_log"] = True
        print(
            f"[raw-pose] episode {raw_pose.episode} from index {raw_pose.start_index}: "
            f"{raw_pose.n} poses, press={raw_pose.stiffness is not None}"
        )

    if mold_runtime is not None:
        # v3r and liftos train ΔR against the query TCP. Causal replay does not.
        _tcp_rot = gt_replay is None and any(
            token in f"{_task_name} {_dataset_path_cfg}"
            for token in ("field_v3r", "liftos")
        )
        mold_runtime.tcp_relative_rotation = _tcp_rot
        from surface.backends.hardware.mold_aware_runtime import tcp_rot_newest_enabled
        from surface.policy.pose_ensemble import DECAY_M as _pose_decay
        from surface.policy.pose_ensemble import enabled as pose_ensemble_enabled

        mold_runtime.tcp_rot_newest = bool(_tcp_rot and tcp_rot_newest_enabled())
        if pose_ensemble_enabled() and tcp_rot_newest_enabled():
            raise RuntimeError(
                "UMIFT_POSE_ENSEMBLE and UMIFT_TCP_ROT_NEWEST cannot both be set"
            )
        if _tcp_rot:
            print(f"[mold] rotation is R_tcp @ ΔR ({_task_name})")
        if mold_runtime.tcp_rot_newest:
            print("[mold] TCP-relative ΔR executes the newest chunk only")
        elif tcp_rot_newest_enabled():
            print("[mold] newest-chunk flag ignored: this run is not TCP-relative")
        if pose_ensemble_enabled():
            if r4vt:
                r4_pose_ensemblers = make_action_chunk_ensemblers(
                    id_list, _pose_decay
                )
                print(
                    "[mold] pose ensemble on: integrate the chunk, then average "
                    f"overlapping SE3 targets, decay {_pose_decay:g}"
                )
                print(
                    "[mold] jump guard checks the executed blended steps "
                    "and the next blended target"
                )
            else:
                print("[mold] pose-ensemble flag ignored: not an r4vt run")
        if tcp_offset_mm:
            print(
                f"[mold] tcp offset {tcp_offset_mm:+.1f} mm along tool z. "
                "Foot and delta_n use that point. Commands are shifted back "
                "onto the pendant TCP."
            )
        if dn_bias_mm:
            print(
                f"[mold] δn bias {dn_bias_mm:+.1f} mm when |F·n| ≥ 2 N "
                "or signed distance < 3 mm"
            )

    #########################################
    # main loop starts
    #########################################
    while True:
        printOrNot(vbs_h1, "New episode. Episode ID: ", episode_id)
        # Reserve the log before approach, jog, or schedule_controls.
        episode_ts = int(time.time())
        if gt_replay is not None:
            rollout_id = gt_replay_rollout_id(gt_replay.episode, episode_ts)
        else:
            rollout_id = make_rollout_id(
                pipeline_para["ckpt_path"], episode_id, ts=episode_ts
            )
        if os.environ.get("UMIFT_RUN_DIR", "").strip():
            from surface.backends.hardware.launch import prepare_episode_log

            episode_log_path = str(prepare_episode_log(control_log_folder_path))
        else:
            episode_log_path = os.path.join(control_log_folder_path, rollout_id)
            if os.path.exists(episode_log_path):
                raise RuntimeError(f"refusing to overwrite log {episode_log_path}")
            if os.environ.get("UMIFT_LAUNCH_RESOLVED", "").strip():
                from surface.backends.hardware.launch import write_launch_record

                write_launch_record(episode_log_path)
        if gt_replay is not None:
            gt_replay.reset()
        if r4_jump_guard is not None:
            r4_jump_guard.reset()
        approach_logged = False
        policy_hold = False
        demo_path_base = None
        demo_stamps = None
        if r4vt:
            policy_episode = (
                None if gt_replay is not None else read_policy_start_episode()
            )
            if gt_replay is not None and mold_T_fixture_from_base is not None:
                from surface.backends.hardware.mold_aware_runtime import shift_fixture_up

                start_fix = shift_fixture_up(gt_replay.start_pose7, bench_lift_m)
                start_base = pose7_change_frame(
                    start_fix, np.linalg.inv(mold_T_fixture_from_base)
                )
                pose_note = f"recorded episode {gt_replay.episode}"
                if bench_lift_m:
                    pose_note += f", lifted {bench_lift_m * 1e3:.0f} mm fixture up"
            elif gt_replay is not None:
                from surface.backends.hardware.mold_aware_runtime import shift_fixture_up

                start_base = shift_fixture_up(gt_replay.start_pose7, bench_lift_m)
                pose_note = f"recorded episode {gt_replay.episode}, fixture frame"
            else:
                if policy_episode is not None:
                    zpath = zarr_for_policy_start(fallback=dataset_start_zarr)
                    if zpath is None:
                        raise RuntimeError(
                            "[policy-start] No zarr for "
                            f"UMIFT_POLICY_START_EPISODE={policy_episode}."
                        )
                    if mold_T_fixture_from_base is None:
                        raise RuntimeError(
                            "[policy-start] No fixture extrinsics. Not moving."
                        )
                    start_index = read_policy_start_index()
                    pose_fix = frame_pose7(zpath, policy_episode, start_index)
                    demo_stamps = None
                    if demo_lookback_enabled():
                        path_fix, demo_stamps, demo_hold_s = demo_lookback_poses(
                            zpath, policy_episode, start_index, POLICY_LOOKBACK_S
                        )
                        pose_fix = path_fix[0]
                    if dataset_poses_are_fixture(zpath):
                        to_base = np.linalg.inv(mold_T_fixture_from_base)
                        start_base = pose7_change_frame(pose_fix, to_base)
                        if demo_lookback_enabled():
                            demo_path_base = np.stack(
                                [
                                    pose7_change_frame(pose, to_base)
                                    for pose in path_fix
                                ]
                            )
                    else:
                        start_base = np.asarray(pose_fix, dtype=np.float64).reshape(7)
                        if demo_lookback_enabled():
                            demo_path_base = np.asarray(path_fix, dtype=np.float64)
                    pose_note = (
                        f"episode {policy_episode} first frame"
                        if start_index == 0
                        else f"episode {policy_episode} index {start_index}"
                    )
                    if demo_path_base is not None:
                        pose_note += (
                            f", demo lookback {POLICY_LOOKBACK_S:.0f}s "
                            f"({len(demo_path_base)} poses, hold {demo_hold_s:.1f}s)"
                        )
                else:
                    start_base = np.asarray(
                        env.get_observation_from_buffer()["ts_pose_fb_0"][-1],
                        dtype=np.float64,
                    ).reshape(7)
                    pose_note = "current TCP"
            pose_txt = " ".join(f"{float(v):.5f}" for v in np.asarray(start_base).reshape(7))
            print(f"[r4vt] start pose (right_base, {pose_note}): {pose_txt}")
            _write_run_meta_if_requested(
                start_base,
                pose_note,
                control_para,
                pipeline_para,
                mode="replay" if gt_replay is not None else "policy",
            )
            approached = False
            approach_logged = False
            rot_cap = MAX_ROT_STEP_DEG if policy_episode is not None else None
            if policy_episode is not None:
                apply_policy_wrist_winding(
                    env,
                    start_base,
                    python=str(control_para["keyence_python"]),
                    ip=str(control_para["layup_eval_right_ip"]),
                )
            if mold_runtime is not None and mold_T_fixture_from_base is not None:
                # The descent is open-loop. Start the episode log first so the
                # bump, if there is one, is in robot_data.
                env.start_saving_data_for_a_new_episode()
                approach_logged = True
                approached = approach_start_pose(
                    env,
                    start_base,
                    mold_runtime.field,
                    mold_T_fixture_from_base,
                    pipeline_para["hardware_config_path"],
                    table_normal=mold_runtime._table_normal,
                    table_offset=mold_runtime._table_offset,
                    max_rot_step_deg=rot_cap,
                    stop_at_contact=policy_episode is not None,
                )
            if policy_episode is not None:
                if not approached:
                    raise RuntimeError("[policy-start] Approach did not run. Aborting.")
                _wait_policy_descent(
                    env,
                    start_base,
                    mold_runtime.field,
                    mold_T_fixture_from_base,
                    max_rot_step_deg=MAX_ROT_STEP_DEG,
                )
                confirm_policy_start_reached(
                    env,
                    start_base,
                    python=str(control_para["keyence_python"]),
                    ip=str(control_para["layup_eval_right_ip"]),
                    field=mold_runtime.field,
                    T_fixture_from_base=mold_T_fixture_from_base,
                )
                policy_hold = True
                input("At the start pose. Press Enter to begin.")
            elif approached:
                input("At the start pose. Press Enter to begin.")
            else:
                print("[r4vt] Jog the right arm to that pose, then press Enter.")
                input()
            start_cmd = ""
        else:
            if gt_replay is not None:
                if mold_T_fixture_from_base is not None:
                    start_base = gt_replay.start_pose_base(mold_T_fixture_from_base)
                    frame_name = "right_base"
                else:
                    start_base = gt_replay.start_pose7
                    frame_name = "fixture"
                pose_txt = " ".join(
                    f"{float(v):.5f}" for v in np.asarray(start_base).reshape(7)
                )
                print(
                    f"[gt-replay] recorded start pose ({frame_name}) "
                    f"episode {gt_replay.episode}: {pose_txt}"
                )
                print("[gt-replay] Jog the right arm to that pose, then press Enter.")
            start_cmd = input(
                "Press Enter to start the episode. "
                "d: dataset start pose. t: training-mold start pose. "
            )
        if start_cmd.strip().lower() == "d":
            move_to_dataset_start_pose(
                env,
                id_list,
                dataset_zarr=dataset_start_zarr,
                hardware_config_path=pipeline_para["hardware_config_path"],
            )
            input("Press Enter to start the episode.")
        elif start_cmd.strip().lower() == "t":
            move_to_trainmold_start_pose(
                env,
                id_list,
                hardware_config_path=pipeline_para["hardware_config_path"],
            )
            input("Press Enter to start the episode.")

        # env.start_saving_data_for_a_new_episode(pipeline_para["episode_data_save_path"])
        if not (r4vt and approach_logged):
            env.start_saving_data_for_a_new_episode()

        log = None
        log_store = None
        horizon_count = 0
        clamp_refusal_streak = 0
        if os.environ.get("UMIFT_R1REL_LOCAL") == "1":
            from surface.backends.hardware.r1rel_local import reset_online_carry

            reset_online_carry()
            from surface.backends.hardware.mold_aware_runtime import reset_lateral_accum

            reset_lateral_accum()
        # Per-episode mold metrics (filled when mold_runtime is on).
        ep_sd: List[float] = []
        ep_force: List[float] = []
        ep_tilt: List[float] = []
        ep_seam_mm: List[float] = []
        ep_seam_deg: List[float] = []
        ep_n_clamp_steps = 0
        ep_n_action_steps = 0
        ep_n_safety_stops = 0
        ep_n_holds = 0
        ep_jump_holds: List[dict] = []
        ep_jump_aborted = False
        ep_safety_reasons: List[str] = []
        prev_seam_x: Optional[np.ndarray] = None
        prev_seam_R: Optional[np.ndarray] = None
        cam_rec: Optional[RolloutCamRecorder] = None
        if control_para.get("record_rollout_cameras", False) and isinstance(
            env, ManipServerLayupEnv
        ):
            try:
                cam_rec = RolloutCamRecorder(
                    Path(episode_log_path) / "cameras",
                    orbbec_v4l=str(
                        control_para.get("orbbec_v4l_device", DEFAULT_ORBBEC_V4L)
                    ),
                )
                cam_rec.start()
                env.set_wrist_raw_rgb_sink(cam_rec.push_wrist_rgb)
                printOrNot(vbs_h1, "Rollout cameras →", cam_rec.out_dir)
            except Exception as exc:
                print_red(f"[rollout-cam] start failed (continuing without): {exc}")
                cam_rec = None
        if scan_monitor is not None:
            scan_monitor.reset()
        if mold_runtime is not None:
            mold_runtime.reset()
        if r4vt:
            r4_action_ensembler.reset()
        if r4_pose_ensemblers is not None:
            for _ensembler in r4_pose_ensemblers.values():
                _ensembler.reset()
        if control_para["enable_control_log"]:
            log_store = zarr.DirectoryStore(path=episode_log_path)
            log = zarr.open(store=log_store, mode="w-")
            log.attrs["sparse_execution_horizon"] = int(
                control_para["sparse_execution_horizon"]
            )
            log.attrs["enable_ensemble_chunking"] = bool(
                control_para.get("enable_ensemble_chunking", False)
            )
            log.attrs["ensemble_decay_m"] = (
                0.005
                if r4_pose_ensemblers is not None
                else float(control_para.get("ensemble_decay_m", 0.0))
            )
            log.attrs["ensemble_mode"] = (
                "pose"
                if r4_pose_ensemblers is not None
                else ("action_blend" if r4vt else "pose")
            )
            log.attrs["decode_dt_s"] = float(
                sparse_action_down_sample_steps
                * p_timestep_s
                * (1.0 if r4vt else control_para["slow_down_factor"])
            )
            log.attrs["episode_id"] = int(episode_id)
            log.attrs["rollout_id"] = rollout_id
            log.attrs["episode_data_folder"] = env.get_episode_folder()
            log.attrs["ckpt_path"] = pipeline_para["ckpt_path"]
            log.attrs["hardware_config_path"] = pipeline_para["hardware_config_path"]
            if mold_runtime is not None:
                log.attrs["mold_run_type"] = mold_run_type
                log.attrs["mold_aware_dry_run"] = bool(mold_runtime.dry_run)
                log.attrs["mold_aware_field_npz"] = str(
                    control_para["mold_aware_field_npz"]
                )
                log.attrs["max_tangential_speed_mps"] = float(
                    mold_runtime.limits.max_tangential_speed_mps
                )
                if r4vt:
                    log.attrs["enable_delta_n_floor"] = bool(
                        mold_runtime.limits.enable_delta_n_floor
                    )
                    log.attrs["bench_dn_floor_mm"] = float(bench_dn_floor_m * 1e3)
                    log.attrs["abort_on_measured_mesh_distance"] = bool(
                        mold_runtime.limits.abort_on_measured_mesh_distance
                    )
                    log.attrs["max_tcp_penetration_m"] = float(
                        control_para["max_tcp_penetration_m"]
                    )
                    log.attrs["wrench_hold_n"] = float(control_para["wrench_hold_n"])
                    log.attrs["bench_lift_m"] = float(bench_lift_m)
            log.attrs["log_policy_vision"] = bool(control_para["log_policy_vision"])
            log.attrs["layup_eval_low_ply"] = str(control_para["layup_eval_low_ply"])
            log.attrs["stiffness_floor_enabled"] = stiffness_floor is not None
            if stiffness_floor is not None:
                log.attrs["stiffness_floor_n_per_m"] = float(stiffness_floor)
            log.attrs["hist_stiffness"] = bool(hist_stiffness_enabled())
            if gt_replay is not None:
                log.attrs["mode"] = "gt_replay"
                log.attrs["gt_replay_episode"] = int(gt_replay.episode)
            printOrNot(vbs_h1, "Control log:", episode_log_path)
            printOrNot(vbs_h1, "Rollout ID:", rollout_id)

        # Fresh temporal ensemblers for each episode (zero-added-latency blending).
        action_ensemblers = None
        if control_para.get("enable_ensemble_chunking", False):
            action_ensemblers = make_action_chunk_ensemblers(
                id_list=id_list,
                decay_m=float(control_para.get("ensemble_decay_m", 0.0)),
            )
            printOrNot(
                vbs_h1,
                "Ensemble action chunking ENABLED "
                f"(decay_m={control_para.get('ensemble_decay_m', 0.0)})",
            )

        episode_initial_time_s = env.current_hardware_time_s
        _v4_wrench_over = False
        if os.environ.get("UMIFT_V4_FIELD", "").strip().lower() in ("1", "true", "yes", "on"):
            from surface.backends.hardware.v4_field_runtime import reset_online_carry

            reset_online_carry()
            _vt_mm = os.environ.get("UMIFT_VT_MAX_DEPTH_MM", "").strip()
            _wrench_n = os.environ.get("UMIFT_WRENCH_MAX_N", "").strip()
            _press_n = os.environ.get("UMIFT_PRESS_FORCE_MAX_N", "").strip()
            _k_max_txt = os.environ.get("UMIFT_STIFFNESS_MAX", "").strip()
            _k_tan_txt = os.environ.get("UMIFT_TANGENTIAL_STIFFNESS", "").strip()
            if _vt_mm or _wrench_n or _press_n or _k_max_txt or _k_tan_txt:
                print(
                    "[v4] caps "
                    f"vt_depth={_vt_mm or 'off'} mm "
                    f"wrench={_wrench_n or 'off'} N "
                    f"press={_press_n or 'off'} N "
                    f"k_press={_k_max_txt or 'off'} N/m "
                    f"k_tan={_k_tan_txt or '3000'} N/m",
                    flush=True,
                )
        if ffsA_source is not None:
            ffsA_source.reset()
        last_scan_time_s = -float("inf")
        killer = GracefulKiller()
        if policy_hold and demo_path_base is not None:
            print(
                f"[policy-start] Playing {POLICY_LOOKBACK_S:.0f} s of episode "
                f"{policy_episode} ending at index {read_policy_start_index()}. "
                "The lookback is that motion, not a hold."
            )
            env.schedule_controls(
                pose7_cmd=demo_path_base.T,
                timestamps=(demo_stamps + env.current_hardware_time_s) * 1000,
            )
            time.sleep(float(demo_stamps[-1]) + 0.3)
        elif policy_hold:
            print(
                f"[policy-start] Holding still for {POLICY_LOOKBACK_S:.0f} s "
                "so the lookback is this pose."
            )
            time.sleep(POLICY_LOOKBACK_S)
        if r4vt and mold_runtime is not None and mold_T_fixture_from_base is not None:
            from surface.backends.hardware.mold_aware_runtime import LEAD_IN_SPEED_MPS, lead_in_poses, lead_in_seconds

            lead_s = lead_in_seconds()
            if lead_s > 0.0 and demo_path_base is not None:
                print(
                    "[lead-in] skipped. The demo lookback already ended on "
                    "the start index. UMIFT_LEAD_IN_S walks away along +t2."
                )
                lead_s = 0.0
            if lead_s > 0.0:
                current = np.asarray(
                    env.get_observation_from_buffer()["ts_pose_fb_0"][-1],
                    dtype=np.float64,
                ).reshape(7)
                current_fix = pose7_change_frame(current, mold_T_fixture_from_base)
                poses_fix = lead_in_poses(mold_runtime.field, current_fix, lead_s)
                base_from_fix = np.linalg.inv(mold_T_fixture_from_base)
                poses_base = np.stack(
                    [pose7_change_frame(pose, base_from_fix) for pose in poses_fix]
                )
                print(
                    f"[lead-in] {lead_s:.1f} s along +t2 at "
                    f"{LEAD_IN_SPEED_MPS * 100:.0f} cm/s before the policy."
                )
                stamps = np.linspace(0.0, lead_s, len(poses_base))
                env.schedule_controls(
                    pose7_cmd=poses_base.T,
                    timestamps=(stamps + env.current_hardware_time_s) * 1000,
                )
                time.sleep(lead_s + 0.3)
        while not killer.kill_now:
            horizon_initial_time_s = env.current_hardware_time_s
            printOrNot(vbs_h1, "Starting new horizon at ", horizon_initial_time_s)
            gt_meas_pose = None
            r4_keep_len = None
            r4_jump_abort = False
            horizon_dn_contact = False
            if gt_replay is not None and not gt_replay.remaining():
                print("[gt-replay] recorded labels are finished")
                break
            if raw_pose is not None and not raw_pose.remaining():
                print("[raw-pose] recorded poses are finished")
                break

            # Periodic mid-episode laser scan interrupt: pauses RTDE control,
            # runs a one-shot run_layup_scan.py, loads the new heatmap, then
            # resumes RTDE control -- all inside run_layup_scan_periodic(),
            # blocking this single-threaded loop. Nothing below this point
            # runs until it returns, which is what keeps the D405/pose/wrench
            # buffers' *observed* history uncorrupted (same reasoning the old
            # ScanPauseController relied on); the loop simply resumes calling
            # env.get_observation_from_buffer() fresh afterward.
            if (
                periodic_scan_enabled
                and horizon_initial_time_s - last_scan_time_s
                >= control_para["periodic_scan_interval_s"]
            ):
                scan_id = next_scan_id
                next_scan_id += 1
                printOrNot(
                    vbs_h1, f"Pausing for periodic laser scan (scan_id={scan_id})..."
                )
                outcome = run_layup_scan_periodic(
                    env=env, scan_id=scan_id, control_para=control_para
                )
                if outcome.success:
                    printOrNot(
                        vbs_h1,
                        f"Scan {scan_id} complete: {outcome.session_dir} "
                        f"(duration={outcome.duration_s:.1f}s)",
                    )
                else:
                    print_red(f"[Episode {episode_id}] Scan {scan_id} FAILED: {outcome.error}")
                # Real wall-clock time passed during the scan; refresh both
                # the horizon clock (used below for execution-duration sleep
                # math) and the periodic-scan clock (measured from when this
                # scan actually finished, not when it was due).
                horizon_initial_time_s = env.current_hardware_time_s
                last_scan_time_s = horizon_initial_time_s

            obs_raw = env.get_observation_from_buffer()
            if tcp_offset_mm and "ts_pose_fb_0" in obs_raw:
                obs_raw["ts_pose_fb_0"] = _shift_pose7(
                    obs_raw["ts_pose_fb_0"], tcp_offset_mm
                )

            # # plot the rgb image
            # if len(id_list) == 1:
            #     rgb = obs_raw["rgb_0"][-1]
            # else:
            #     rgb = np.vstack([obs_raw[f"rgb_{i}"][-1] for i in id_list])
            # bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # cv2.imshow("image", bgr)
            # cv2.waitKey(10)

            # visualize all vision modalities
            images_to_stack = []
            for key in vision_key:
                im = obs_raw[key][-1]

                if key == "depth_0":
                    # Normalize float16 depth to uint8 for display
                    depth_raw = im.squeeze()  # (H, W) if needed
                    depth_norm = depth_raw / depth_clip  # Normalize to [0, 1]
                    im = (depth_norm * 255).astype(np.uint8)
                else:
                    # Convert RGB to BGR for OpenCV
                    im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)

                images_to_stack.append(im)

            # The popup is drawn after inference (below) so the scan panel shows exactly
            # what the policy received for this query. Without the panel, draw it now.
            if not show_scan_panel:
                cv2.imshow("image", stack_for_display(images_to_stack))
                cv2.waitKey(10)

            obs_task = dict()

            # hack for UMIFT
            for id in id_list:
                if f"rgb_{id}" not in obs_raw:
                    # sampling done based on rgb_time_stamps during training. During inference, rgb time and ultrawide time are the same as both sample at 60Hz
                    obs_raw[f"rgb_time_stamps_{id}"] = obs_raw[
                        f"ultrawide_time_stamps_{id}"
                    ]
            from surface.backends.hardware.mold_aware_runtime import align_obs_to_image

            # Keep the poses that are newer than the image. The packer smooth
            # needs that half-window, and align_obs trims them away.
            _r1_pose = _r1_time = None
            if os.environ.get("UMIFT_R1REL_LOCAL") == "1" and "ts_pose_fb_0" in obs_raw:
                _r1_pose = np.asarray(obs_raw["ts_pose_fb_0"], dtype=np.float64).copy()
                _r1_time = np.asarray(obs_raw["robot_time_stamps_0"], dtype=np.float64).copy()
            _v4_pose = _v4_time = None
            if os.environ.get("UMIFT_V4_FIELD", "").strip().lower() in ("1", "true", "yes", "on") and "ts_pose_fb_0" in obs_raw:
                _v4_pose = np.asarray(obs_raw["ts_pose_fb_0"], dtype=np.float64).copy()
                _v4_time = np.asarray(obs_raw["robot_time_stamps_0"], dtype=np.float64).copy()
            align_report = align_obs_to_image(
                obs_raw,
                id_list,
                hardware_now_s=env.current_hardware_time_s,
                wall_now_s=time.time(),
            )
            if _r1_pose is not None:
                from surface.backends.hardware.r1rel_local import ingest_base_poses, set_packer_query_time
                from surface.backends.hardware.cmd_base import on_query

                ingest_base_poses(_r1_pose, _r1_time, obs_raw.get("rgb_time_stamps_0"))
                if "robot_time_stamps_0" in obs_raw and len(obs_raw["robot_time_stamps_0"]):
                    set_packer_query_time(float(np.asarray(obs_raw["robot_time_stamps_0"]).reshape(-1)[-1]))
                on_query(env, controller, env.current_hardware_time_s)
            if _v4_pose is not None:
                from surface.backends.hardware.v4_field_runtime import ingest_base_poses, set_packer_query_time

                ingest_base_poses(_v4_pose, _v4_time, obs_raw.get("rgb_time_stamps_0"))
                if "robot_time_stamps_0" in obs_raw and len(obs_raw["robot_time_stamps_0"]):
                    set_packer_query_time(float(np.asarray(obs_raw["robot_time_stamps_0"]).reshape(-1)[-1]))
            if align_report is not None and align_report.get("pose_ms") is not None:
                wrench_ms = align_report["wrench_ms"]
                wrench_txt = "n/a" if wrench_ms is None else f"{wrench_ms:.1f} ms"
                align_line = (
                    f"[align] |t_pose-t_rgb| {align_report['pose_ms']:.1f} ms"
                    f" |t_wrench-t_rgb| {wrench_txt}"
                )
                if align_report["warn"]:
                    print_red(align_line + "  warn: over 10 ms")
                else:
                    print(align_line)
            # import pdb; pdb.set_trace()

            # Mold-aware: fill mold_* from tip in *fixture* frame (field frame).
            # Live ts_pose_fb is right_base; restore it after fill so eef packing
            # still sees base poses (preprocess applies T_fixture_from_base).
            mold_fill = None
            if mold_runtime is not None:
                assert mold_T_fixture_from_base is not None
                pose_base = np.asarray(obs_raw["ts_pose_fb_0"], dtype=np.float64)
                obs_raw["ts_pose_fb_0"] = pose7_batch_to_fixture(
                    pose_base, mold_T_fixture_from_base
                )
                mold_fill = mold_runtime.fill_obs_raw(
                    obs_raw, robot_id=0, train_frame=_mold_train_frame
                )
                pose_fix = np.asarray(obs_raw["ts_pose_fb_0"], dtype=np.float64)
                obs_raw["ts_pose_fb_0"] = pose_base
                if gt_replay is not None and len(pose_fix):
                    gt_meas_pose = pose_fix[-1].copy()
                hard_obs = mold_runtime.last_hard_triggers
                if hard_obs:
                    print_red(f"[mold][safety] obs hard_triggers={hard_obs}")
                    ep_n_safety_stops += 1
                    ep_safety_reasons.extend(hard_obs)
                    if control_para["mold_aware_abort_on_safety"]:
                        print_red("[mold] aborting episode due to safety trigger")
                        from surface.backends.hardware.r1rel_guards import (
                            obs_force_n,
                            record_abort,
                        )

                        record_abort(
                            episode_log_path,
                            hard_obs,
                            obs_force_n(obs_raw),
                            env.current_hardware_time_s,
                        )
                        break
                # Live contact / tilt / force samples (one per policy query).
                if mold_fill:
                    sd_now = float(mold_fill["sd"][-1])
                    ep_sd.append(sd_now)
                    R_now = mold_fill["R"][-1]
                    from surface.labels.fixb_labels import pose7_to_Rp as _pose7_tilt

                    R_tool, _ = _pose7_tilt(pose_fix[-1].reshape(1, 7))
                    ep_tilt.append(
                        tool_tilt_deg(R_tool[0], R_now, mold_runtime.R_off)
                    )
                    if horizon_count == 0:
                        print(
                            f"[mold][frames] tip_base={pose_base[-1,:3]} "
                            f"tip_fix={pose_fix[-1,:3]} sd={sd_now:.4f} m "
                            f"n={mold_fill['normal'][-1]}"
                        )
                wkey = "wrench_left_0" if "wrench_left_0" in obs_raw else None
                if wkey is None and "wrench_0" in obs_raw:
                    wkey = "wrench_0"
                if wkey is not None:
                    w = np.asarray(obs_raw[wkey][-1], dtype=np.float64).reshape(-1)
                    ep_force.append(float(np.linalg.norm(w[:3])))
                    if mold_fill:
                        from surface.labels.dn_bias import in_contact as _dn_in_contact
                        from surface.labels.fixb_labels import pose7_to_Rp as _pose7_fn

                        tool_R, _ = _pose7_fn(pose_fix[-1].reshape(1, 7))
                        fn_now = abs(
                            float(np.dot(tool_R[0] @ w[:3], mold_fill["normal"][-1]))
                        )
                        horizon_dn_contact = _dn_in_contact(
                            fn_now, float(mold_fill["sd"][-1])
                        )
                    if r4vt or _r1rel_on:
                        if _r1rel_on and mold_fill:
                            from surface.backends.hardware.r1rel_guards import update as r1rel_guard_update

                            decision = r1rel_guard_update(
                                mold_runtime, mold_fill["sd"], ep_force[-1]
                            )
                        else:
                            decision = mold_runtime.wrench_hold_update(ep_force[-1])
                        if decision == "abort":
                            print_red(
                                f"[mold][safety] wrench {ep_force[-1]:.1f} N "
                                "still over the hold cap; aborting"
                            )
                            ep_n_safety_stops += 1
                            ep_safety_reasons.append("wrench_abort")
                            from surface.backends.hardware.r1rel_guards import record_abort

                            record_abort(
                                episode_log_path,
                                "wrench_abort",
                                ep_force[-1],
                                env.current_hardware_time_s,
                            )
                            break
                        if decision == "hold":
                            ep_n_holds += 1
                            print_yellow(
                                f"[mold][hold] wrench {ep_force[-1]:.1f} N "
                                f">= {mold_runtime.limits.wrench_hold_n:.0f} N; "
                                "holding this replan"
                            )
                            time.sleep(max(0.0, execution_duration_s))
                            continue
                elif mold_fill:
                    from surface.labels.dn_bias import in_contact as _dn_in_contact

                    horizon_dn_contact = _dn_in_contact(0.0, float(mold_fill["sd"][-1]))

            # v4 world-frame virtual targets are not the r4 wrench hold.
            # UMIFT_WRENCH_MAX_N holds one replan, then aborts if still over.
            _wrench_cap = os.environ.get("UMIFT_WRENCH_MAX_N", "").strip()
            if (
                _wrench_cap
                and os.environ.get("UMIFT_V4_FIELD", "").strip().lower()
                in ("1", "true", "yes", "on")
            ):
                _wkey = "wrench_left_0" if "wrench_left_0" in obs_raw else None
                if _wkey is None and "wrench_0" in obs_raw:
                    _wkey = "wrench_0"
                if _wkey is not None:
                    _mag = float(
                        np.linalg.norm(
                            np.asarray(obs_raw[_wkey][-1], dtype=np.float64).reshape(-1)[:3]
                        )
                    )
                    _cap_n = float(_wrench_cap)
                    if _mag >= _cap_n:
                        if _v4_wrench_over:
                            print_red(
                                f"[wrench] |F| {_mag:.1f} N still over {_cap_n:.0f} N; aborting"
                            )
                            ep_n_safety_stops += 1
                            ep_safety_reasons.append("wrench_abort")
                            from surface.backends.hardware.r1rel_guards import record_abort

                            record_abort(
                                episode_log_path,
                                "wrench_abort",
                                _mag,
                                env.current_hardware_time_s,
                            )
                            break
                        _v4_wrench_over = True
                        ep_n_holds += 1
                        print_yellow(
                            f"[wrench] |F| {_mag:.1f} N >= {_cap_n:.0f} N; "
                            "holding this replan"
                        )
                        time.sleep(max(0.0, execution_duration_s))
                        continue
                    _v4_wrench_over = False

            raw_to_obs_inference(obs_raw, obs_task, shape_meta)

            # hacks for UMIFT
            for id in id_list:
                # Since training data and policy use meter, but real gripper hardware uses mm
                if f"robot{id}_gripper" in obs_task["obs"]:
                    obs_task["obs"][f"robot{id}_gripper"] = (
                        obs_task["obs"][f"robot{id}_gripper"]
                        / control_para["gripper_action_scale"]
                    )
                # Training real data seems to have a mismatch in rgb channels
                # obs_task["obs"][f"rgb_{id}"] = obs_task["obs"][f"rgb_{id}"][:,[2,1,0],:,:]

                if control_para["set_wrench_fb_to_zero"]:
                    if f"robot{id}_eef_wrench_left" in obs_task["obs"]:
                        obs_task["obs"][f"robot{id}_eef_wrench_left"] = np.zeros_like(
                            obs_task["obs"][f"robot{id}_eef_wrench_left"]
                        )
                        obs_task["obs"][f"robot{id}_eef_wrench_right"] = np.zeros_like(
                            obs_task["obs"][f"robot{id}_eef_wrench_right"]
                        )

            if control_para["set_depth_to_zero"] and "depth_0" in obs_task["obs"]:
                obs_task["obs"]["depth_0"] = np.zeros_like(obs_task["obs"]["depth_0"])

            assert (
                action_type == "pose9pose9s1a2"
                or action_type == "pose9"
                or action_type == "pose9g1"
            ), f"Unsupported action type: {action_type}"

            # Run inference. GT replay never calls the policy; it fills
            # last_raw_action with the next label chunk and then uses the
            # same postprocess (r1rel) or the same decode block (r4vt).
            if gt_replay is not None:
                raw_action, _label_idx = gt_replay.current()
                raw_action = np.asarray(raw_action, dtype=np.float64)
                if raw_action.shape[-1] == 10:
                    from surface.backends.hardware.mold_aware_runtime import expand_r4_action

                    raw_action = expand_r4_action(raw_action)
                controller.last_raw_action = raw_action
                if r4vt:
                    n_rows = controller.last_raw_action.shape[0]
                    eye = np.repeat(np.eye(4)[None], n_rows, axis=0)
                    action_sparse_target_mats = [eye]
                    action_sparse_vt_mats = [eye.copy()]
                    action_stiffnesses = [controller.last_raw_action[:, 18]]
                    action_eoat = [controller.last_raw_action[:, 19:21]]
                else:
                    obs_sampled = controller.sample_sparse_obs(obs_task)
                    _obs_policy, SE3_WBase = controller.preprocess_policy_obs(
                        obs_sampled
                    )
                    controller.SE3_WBase = SE3_WBase
                    controller.last_obs_policy = _obs_policy
                    (
                        action_sparse_target_mats,
                        action_sparse_vt_mats,
                        action_stiffnesses,
                        action_eoat,
                    ) = controller.action_postprocess(
                        controller.last_raw_action,
                        SE3_WBase,
                        controller.id_list,
                        controller.fix_orientation,
                    )
            elif raw_pose is not None:
                nom, vt, stiff = raw_pose.chunk()
                action_sparse_target_mats = [nom]
                action_sparse_vt_mats = [vt]
                action_stiffnesses = None if stiff is None else [stiff]
                action_eoat = [np.zeros((nom.shape[0], 2), dtype=np.float64)]
                controller.last_raw_action = None
            elif action_type == "pose9":
                action_sparse_target_mats = controller.compute_one_horizon_action(
                    obs_task["obs"], device
                )
                action_sparse_vt_mats = action_sparse_target_mats.copy()
                action_stiffnesses = None
                action_eoat = None
            elif action_type == "pose9g1":
                (
                    action_sparse_target_mats,
                    action_eoat_pos,
                ) = controller.compute_one_horizon_action(obs_task["obs"], device)
                action_sparse_vt_mats = action_sparse_target_mats.copy()
                action_stiffnesses = None
                action_eoat = [np.array] * len(id_list)
                for id in id_list:
                    action_eoat[id] = np.zeros([sparse_action_horizon, 2])
                    action_eoat[id][:, 0] = np.squeeze(action_eoat_pos[id])
            elif action_type == "pose9pose9s1a2":
                (
                    action_sparse_target_mats,
                    action_sparse_vt_mats,
                    action_stiffnesses,
                    action_eoat,
                ) = controller.compute_one_horizon_action(obs_task["obs"], device)

            # Fix B r2/r3/r4: replace SE3 targets with anchored decode from raw action.
            # Decode in fixture (same as training field); map commands back to base.
            # Absolute r1 keeps action21_postprocess (fixture poses → base via SE3_WF).
            # Relative r1 (r1rel) also keeps it: pose_frames.action=relative makes
            # SE3_WBase the current TCP, so the multiply is current_TCP @ delta.
            if (
                mold_runtime is not None
                and mold_run_type
                in ("r2_world_fixb", "r3_surface_fixb", "r4_world_fixb_tilt")
                and controller.last_raw_action is not None
            ):
                from surface.labels.fixb_labels import pose7_to_Rp as _pose7_to_Rp

                assert mold_T_fixture_from_base is not None
                pose7_fix = pose7_batch_to_fixture(
                    np.asarray(obs_raw["ts_pose_fb_0"][-1], dtype=np.float64),
                    mold_T_fixture_from_base,
                )
                R0, p0 = _pose7_to_Rp(pose7_fix.reshape(1, 7))
                raw_a = np.asarray(controller.last_raw_action, dtype=np.float64)
                carry_snap = None
                if r4vt:
                    exec_now = int(control_para["sparse_execution_horizon"])
                    if r4_pose_ensemblers is not None:
                        from surface.policy.pose_ensemble import snapshot_carry

                        carry_snap = snapshot_carry(mold_runtime)
                    elif getattr(mold_runtime, "tcp_rot_newest", False):
                        raw_a = raw_a[:exec_now]
                    else:
                        r4_action_ensembler.push(horizon_count * exec_now, raw_a)
                        raw_a = r4_action_ensembler.pop(exec_now)
                    dt = fixb_decode_dt(
                        raw_a.shape[0], sparse_action_down_sample_steps, p_timestep_s
                    )
                else:
                    dt = np.full(
                        raw_a.shape[0],
                        sparse_action_down_sample_steps
                        * p_timestep_s
                        * control_para["slow_down_factor"],
                        dtype=np.float64,
                    )
                label_R = None
                if gt_replay is not None and r4vt:
                    from surface.backends.hardware.mold_aware_runtime import ORI_LABEL_HOLD_DEG

                    label_idx = np.asarray(
                        gt_replay.windows[gt_replay.k][: raw_a.shape[0]]
                    )
                    label_R, _label_p = _pose7_to_Rp(gt_replay.demo[label_idx])
                    # Replay only. The internal TCP follows the demo step.
                    # A policy chunk leaves _tcp_step unset and follows the command.
                    mold_runtime._tcp_step = gt_replay.tcp_step(raw_a.shape[0])
                    if os.environ.get("UMIFT_FOOT_FACE_HYST", "").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                    ):
                        if not hasattr(gt_replay, "mold_x"):
                            import surface.backends.hardware.replay_gt as _replay_gt

                            _grp = _replay_gt._open_episode(
                                _replay_gt.R4VT_ZARR, gt_replay.episode
                            )
                            gt_replay.mold_x = np.asarray(
                                _grp["mold_x_s_0"], dtype=np.float64
                            )
                        mold_runtime._demo_feet = gt_replay.mold_x[label_idx]
                        if not hasattr(gt_replay, "mold_R"):
                            gt_replay.mold_R = np.asarray(
                                _grp["mold_R_field_0"], dtype=np.float64
                            ).reshape(-1, 3, 3)
                        mold_runtime._demo_frames = gt_replay.mold_R[label_idx]
                else:
                    mold_runtime._demo_feet = None
                    mold_runtime._demo_frames = None
                decoded = mold_runtime.decode_chunk(
                    raw_a, p0[0], R0[0], dt, label_R=label_R
                )
                if label_R is not None and np.any(decoded["ori_hold"]):
                    print_yellow(
                        f"[mold][hold] orientation > {ORI_LABEL_HOLD_DEG:.0f} deg "
                        f"from the label on {int(np.sum(decoded['ori_hold']))} steps"
                    )
                R_d_fixture = np.asarray(decoded["R_d"], dtype=np.float64).copy()
                # Fixture +Y is down. Lift the commanded foot and the virtual
                # target along −Y so a free-space bench stays off the table.
                # The surface normal is −Y on the flange and −Z on the wall, so
                # lifting along n would slide the wall section sideways.
                if bench_lift_m:
                    from surface.backends.hardware.mold_aware_runtime import shift_fixture_up

                    decoded["x_s"] = shift_fixture_up(decoded["x_s"], bench_lift_m)
                    decoded["x_d"] = shift_fixture_up(decoded["x_d"], bench_lift_m)
                # Robot schedule_controls expects right_base SE3.
                R_base, p_base = se3_batch_fixture_to_base(
                    decoded["R_d"], decoded["x_d"], mold_T_fixture_from_base
                )
                R_field_base, x_s_base = se3_batch_fixture_to_base(
                    decoded["R_field"], decoded["x_s"], mold_T_fixture_from_base
                )
                decoded = dict(decoded)
                decoded["R_d"] = R_base
                decoded["x_d"] = p_base
                decoded["R_field"] = R_field_base
                decoded["x_s"] = x_s_base
                exe_h_preview = int(control_para["sparse_execution_horizon"])
                exe_h_preview = min(exe_h_preview, decoded["x_d"].shape[0])
                # Per-step clamp flags (speed / step / δn / tilt / rot_rate).
                for i in range(exe_h_preview):
                    flags = []
                    if bool(decoded["clamp_speed"][i]):
                        flags.append("speed")
                    if bool(decoded["clamp_step"][i]):
                        flags.append("step")
                    if bool(decoded["clamp_dn"][i]):
                        flags.append("dn")
                    ct = decoded.get("clamp_tilt")
                    if ct is not None and bool(ct[i]):
                        flags.append("tilt")
                    cr = decoded.get("clamp_rot_rate")
                    if cr is not None and bool(cr[i]):
                        flags.append("rot_rate")
                    slew = decoded.get("rd_slew")
                    if slew is not None and bool(slew[i]):
                        flags.append("rd_slew")
                    face = decoded.get("face_hold")
                    if face is not None and bool(face[i]):
                        flags.append("face_hold")
                    mj = decoded.get("mesh_jump_hold")
                    if mj is not None and bool(mj[i]):
                        flags.append("mesh_jump_hold")
                    hop = decoded.get("hop_hold")
                    if hop is not None and bool(hop[i]):
                        flags.append("hop_hold")
                    cap = decoded.get("foot_cap")
                    if cap is not None and bool(cap[i]):
                        flags.append("foot_cap")
                    reanchor = decoded.get("foot_reanchor")
                    if reanchor is not None and bool(reanchor[i]):
                        flags.append("reanchor")
                    ep_n_action_steps += 1
                    if flags:
                        ep_n_clamp_steps += 1
                        print_yellow(
                            f"[mold][clamp] h={horizon_count} step={i} flags={flags}"
                        )
                soft = mold_runtime.last_soft_triggers
                hard = mold_runtime.last_hard_triggers
                if soft:
                    print_yellow(f"[mold][clamp] chunk soft_triggers={soft}")
                if hard:
                    print_red(f"[mold][safety] hard_triggers={hard}")
                    ep_n_safety_stops += 1
                    ep_safety_reasons.extend(hard)
                    if control_para["mold_aware_abort_on_safety"]:
                        print_red("[mold] aborting episode due to safety trigger")
                        from surface.backends.hardware.r1rel_guards import (
                            obs_force_n,
                            record_abort,
                        )

                        record_abort(
                            episode_log_path,
                            hard,
                            obs_force_n(obs_raw),
                            env.current_hardware_time_s,
                        )
                        break
                # Pose ensemble integrates the whole chunk, then blends. A later
                # integrated step can exceed the guard even when the poses that
                # will be sent do not. That path checks the blended targets below.
                if r4vt and r4_jump_guard is not None and r4_pose_ensemblers is None:
                    label_idx = None
                    if gt_replay is not None:
                        label_idx = np.asarray(
                            gt_replay.windows[gt_replay.k][: decoded["x_d"].shape[0]]
                        )
                    n_before = len(r4_jump_guard.holds)
                    x_g, R_g, field_g, aborted = r4_jump_guard.apply(
                        decoded["x_d"],
                        decoded["R_d"],
                        robot_index=label_idx,
                        R_field=decoded["R_field"],
                    )
                    for row in r4_jump_guard.holds[n_before:]:
                        ep_jump_holds.append(row)
                        where = (
                            f"idx {row['robot_index']}"
                            if row["robot_index"] is not None
                            else f"h={horizon_count}"
                        )
                        text = (
                            f"[jump-guard] {'ABORT' if row['abort'] else 'hold'} "
                            f"{where} step {row['step']} "
                            f"pos {row['pos_mm']:.1f} mm rot {row['rot_deg']:.1f} deg "
                            f"run {row['run']}"
                        )
                        if row["abort"]:
                            print_red(text)
                        else:
                            print_yellow(text)
                    n_keep = int(x_g.shape[0])
                    if n_keep == 0:
                        r4_jump_abort = True
                        ep_jump_aborted = True
                        break
                    for key in (
                        "x_s",
                        "sd",
                        "stiffness",
                        "eoat",
                        "v_par",
                        "delta_n",
                        "clamp_speed",
                        "clamp_step",
                        "clamp_dn",
                        "clamp_tilt",
                        "clamp_rot_rate",
                        "rd_slew",
                        "face_hold",
                        "mesh_jump_hold",
                    ):
                        arr = decoded.get(key)
                        if arr is not None and len(arr) == decoded["x_d"].shape[0]:
                            decoded[key] = arr[:n_keep]
                    decoded["x_d"] = x_g
                    decoded["R_d"] = R_g
                    decoded["R_field"] = field_g
                    if r4_pose_ensemblers is None:
                        mold_runtime.note_commanded_rd(R_d_fixture[n_keep - 1])
                    exe_h_preview = n_keep
                    r4_keep_len = n_keep
                    if aborted:
                        r4_jump_abort = True
                        ep_jump_aborted = True
                # The full chunk was integrated for the pose blend. Advance the
                # foot tracker by the executed prefix only; the blend below
                # then anchors the next slew on the scheduled pose.
                if carry_snap is not None:
                    from surface.policy.pose_ensemble import restore_carry

                    restore_carry(mold_runtime, carry_snap)
                    prefix = min(int(exec_now), int(raw_a.shape[0]))
                    dt_prefix = np.asarray(dt, dtype=np.float64).reshape(-1)[:prefix]
                    label_prefix = (
                        None
                        if label_R is None
                        else np.asarray(label_R)[:prefix]
                    )
                    mold_runtime.decode_chunk(
                        raw_a[:prefix],
                        p0[0],
                        R0[0],
                        dt_prefix,
                        label_R=label_prefix,
                    )
                # Chunk-seam jump vs previous executed endpoint.
                # Pose ensemble measures the seam on the blended command below.
                if r4_pose_ensemblers is None:
                    if prev_seam_x is not None:
                        dx = float(
                            np.linalg.norm(decoded["x_d"][0] - prev_seam_x) * 1e3
                        )
                        rel = prev_seam_R.T @ decoded["R_d"][0]
                        ang = float(
                            np.degrees(
                                np.linalg.norm(Rotation.from_matrix(rel).as_rotvec())
                            )
                        )
                        ep_seam_mm.append(dx)
                        ep_seam_deg.append(ang)
                    prev_seam_x = decoded["x_d"][exe_h_preview - 1].copy()
                    prev_seam_R = decoded["R_d"][exe_h_preview - 1].copy()
                if decoded.get("v_par") is not None and "R_field" in decoded:
                    v0 = np.asarray(decoded["v_par"][0], dtype=np.float64).reshape(-1)[:2]
                    rel = np.asarray(decoded["R_field"][0]).T @ np.asarray(decoded["R_d"][0])
                    twist = float(np.degrees(Rotation.from_matrix(rel).as_rotvec()[2]))
                    print(
                        f"[query] |v| {float(np.linalg.norm(v0)):.3f} m/s "
                        f"v {v0[0]:+.3f} {v0[1]:+.3f} twist {twist:+.1f} deg"
                    )
                if (
                    dn_bias_mm
                    and horizon_dn_contact
                    and decoded.get("n_out") is not None
                    and decoded.get("delta_n") is not None
                ):
                    from surface.labels.dn_bias import apply_bias

                    apply_bias(decoded, dn_bias_mm)
                    print(
                        f"[mold] δn bias {dn_bias_mm:+.1f} mm "
                        f"on {len(np.asarray(decoded['delta_n']).reshape(-1))} steps"
                    )
                tgt, vt = mold_runtime.decoded_to_action_mats(decoded)
                action_sparse_target_mats = [tgt]
                action_sparse_vt_mats = [vt]
                action_stiffnesses = [decoded["stiffness"]]
                action_eoat = [decoded["eoat"]]
                obs_raw["_mold_cmd_v"] = np.asarray(decoded["v_par"], dtype=np.float64)
                obs_raw["_mold_cmd_dn"] = np.asarray(decoded["delta_n"], dtype=np.float64)
                obs_raw["_mold_cmd_foot"] = np.asarray(decoded["x_s"], dtype=np.float64)
                # stash for control log
                obs_raw["_mold_decode_x_d"] = decoded["x_d"]
                obs_raw["_mold_decode_x_s"] = decoded["x_s"]
                obs_raw["_mold_decode_sd"] = decoded["sd"]
                obs_raw["_mold_clamp_speed"] = decoded["clamp_speed"]
                obs_raw["_mold_clamp_step"] = decoded["clamp_step"]
                obs_raw["_mold_clamp_dn"] = decoded["clamp_dn"]
                obs_raw["_mold_clamp_tilt"] = decoded.get("clamp_tilt")
                obs_raw["_mold_clamp_rot_rate"] = decoded.get("clamp_rot_rate")
                obs_raw["_mold_mesh_jump_hold"] = decoded.get("mesh_jump_hold")

            # Scan-encoder diagnostics + popup (never allowed to interrupt control).
            scan_encoder_stats = None
            try:
                if scan_monitor is not None:
                    scan_encoder_stats = scan_monitor.update()
                    if scan_encoder_stats is not None:
                        print(scan_monitor.format_line(scan_encoder_stats))
                if show_scan_panel:
                    vision_img = stack_for_display(images_to_stack)
                    scan_obs = (controller.last_obs_policy or {}).get("scan_heatmap_0")
                    if scan_obs is not None:
                        panel = render_scan_panel(
                            scan_obs,
                            height=vision_img.shape[0],
                            crop=scan_is_cropped,
                            text_lines=(
                                scan_monitor.overlay_lines(scan_encoder_stats)
                                if scan_encoder_stats is not None
                                else None
                            ),
                        )
                        vision_img = np.hstack([vision_img, panel])
                    cv2.imshow("image", vision_img)
                    cv2.waitKey(10)
            except Exception as exc:
                print(f"[scan-enc] display/monitor error (ignored): {exc}")

            # Pose actions only. Fix B decode replaces the target mats and is
            # not a fixture/relative pose prediction.
            if mold_run_type not in (
                "r2_world_fixb",
                "r3_surface_fixb",
                "r4_world_fixb_tilt",
            ):
                gate_bad = []
                for id in id_list:
                    ok, dist_m, ang_deg = first_pose_ok(
                        action_sparse_target_mats[id],
                        obs_raw[f"ts_pose_fb_{id}"][-1],
                    )
                    if not ok:
                        gate_bad.append(
                            f"robot {id}: {dist_m * 1000:.1f} mm, {ang_deg:.1f} deg"
                        )
                if gate_bad:
                    print_yellow(
                        f"[first-pose gate] reject h={horizon_count} "
                        + "; ".join(gate_bad)
                        + ". Holding the previous command."
                    )
                    time.sleep(max(0.0, execution_duration_s))
                    continue

            outputs_ts_nominal_targets = [np.array] * len(id_list)
            outputs_ts_targets = [np.array] * len(id_list)
            outputs_ts_stiffnesses = [np.array] * len(id_list)

            if action_type == "pose9pose9s1a2" or action_type == "pose9g1":
                for id in id_list:
                    # hack for UMIFT, since training data and policy use meter, but real gripper hardware uses mm
                    print("Gripper action before scaling: ", action_eoat[id][:, 0])
                    print("Gripper force: ", action_eoat[id][:, 1])
                    action_eoat[id][:, 0] *= control_para["gripper_action_scale"]
                    if control_para["gripper_lookahead_steps"] > 0:
                        action_eoat[id][
                            : -control_para["gripper_lookahead_steps"], :
                        ] = action_eoat[id][
                            control_para["gripper_lookahead_steps"] :, :
                        ]

            if action_stiffnesses is not None:
                print("action_stiffness: ", action_stiffnesses[0])
            stiffness_trace = {}
            # print("action_target_z: ", action_sparse_target_mats[0][:, 2, 3])
            # print("action_virtual_target_z: ", action_sparse_vt_mats[0][:, 2, 3])
            print(
                "action_delta z: ",
                action_sparse_vt_mats[0][:, 2, 3]
                - action_sparse_target_mats[0][:, 2, 3],
            )
            outputs_eoat = action_eoat
            # decode stiffness matrix
            from surface.backends.hardware.mold_aware_runtime import compliance_command, rebuild_hist_stiffness

            floored_by_id = {}
            for id in id_list:
                vt_for_k = action_sparse_vt_mats[id]
                if _vt_clamp_applies(mold_runtime, r4vt, mold_run_type):
                    vt_for_k, _ = _clamp_vt_se3(
                        mold_runtime,
                        action_sparse_target_mats[id],
                        action_sparse_vt_mats[id],
                        mold_T_fixture_from_base,
                    )
                (
                    outputs_ts_nominal_targets[id],
                    outputs_ts_targets[id],
                    outputs_ts_stiffnesses[id],
                    raw_k,
                    floored_k,
                ) = compliance_command(
                    action_sparse_target_mats[id],
                    vt_for_k,
                    None if action_stiffnesses is None else action_stiffnesses[id],
                    obs_raw[f"ts_pose_fb_{id}"][-1],
                    stiffness_floor=stiffness_floor,
                    test_nominal_target=control_para["test_nominal_target"],
                    test_nominal_target_stiffness=control_para[
                        "test_nominal_target_stiffness"
                    ],
                )
                stiffness_trace[id] = (raw_k, floored_k)
                floored_by_id[id] = floored_k

            # the "now" when the observation is taken
            action_start_time_s = obs_raw["robot_time_stamps_0"][-1]
            timestamps = sparse_action_timesteps_s

            if control_para["pausing_mode"]:
                # plot the actions for this horizon using matplotlib
                ax.cla()
                for i, id in enumerate(id_list):
                    # Label only the first robot to avoid duplicate legend entries.
                    label = lambda name: name if i == 0 else None
                    ax.plot3D(
                        action_sparse_target_mats[id][..., 0, 3],
                        action_sparse_target_mats[id][..., 1, 3],
                        action_sparse_target_mats[id][..., 2, 3],
                        color="red",
                        marker="o",
                        markersize=3,
                        label=label("Nominal target"),
                    )

                    ax.plot3D(
                        action_sparse_vt_mats[id][..., 0, 3],
                        action_sparse_vt_mats[id][..., 1, 3],
                        action_sparse_vt_mats[id][..., 2, 3],
                        color="blue",
                        marker="o",
                        markersize=3,
                        label=label("Virtual target"),
                    )

                    ax.plot3D(
                        action_sparse_target_mats[id][
                            : control_para["sparse_execution_horizon"], 0, 3
                        ],
                        action_sparse_target_mats[id][
                            : control_para["sparse_execution_horizon"], 1, 3
                        ],
                        action_sparse_target_mats[id][
                            : control_para["sparse_execution_horizon"], 2, 3
                        ],
                        color="yellow",
                        linewidth=3,
                        marker="o",
                        markersize=4,
                        label=label("Executed nominal"),
                    )

                    ax.plot3D(
                        action_sparse_vt_mats[id][
                            : control_para["sparse_execution_horizon"], 0, 3
                        ],
                        action_sparse_vt_mats[id][
                            : control_para["sparse_execution_horizon"], 1, 3
                        ],
                        action_sparse_vt_mats[id][
                            : control_para["sparse_execution_horizon"], 2, 3
                        ],
                        color="green",
                        linewidth=3,
                        marker="o",
                        markersize=4,
                        label=label("Executed virtual"),
                    )

                    ax.plot3D(
                        obs_raw[f"ts_pose_fb_{id}"][-1][0],
                        obs_raw[f"ts_pose_fb_{id}"][-1][1],
                        obs_raw[f"ts_pose_fb_{id}"][-1][2],
                        color="black",
                        marker="o",
                        markersize=8,
                        label=label("Current TCP"),
                    )

                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_zlabel("Z")
                ax.legend(loc="best")

                set_axes_equal(ax)

                # Process the GUI event loop before input() blocks the main thread.
                flush_matplotlib_figure(fig)

                input("Press Enter to start executing the plotted actions.")

            # Blend overlapping chunk predictions (or hard-cut) down to execution horizon.
            exec_h = int(control_para["sparse_execution_horizon"])
            if r4_keep_len is not None:
                exec_h = min(exec_h, int(r4_keep_len))
            pose_ensemblers = r4_pose_ensemblers
            if pose_ensemblers is None and action_ensemblers is not None and not r4vt:
                pose_ensemblers = action_ensemblers
            use_hist_stiffness = hist_stiffness_enabled()
            if pose_ensemblers is not None:
                start_step = horizon_count * exec_h
                for id in id_list:
                    chunk_len = int(np.asarray(outputs_ts_targets[id]).shape[0])
                    if exec_h > chunk_len:
                        raise ValueError(
                            f"sparse_execution_horizon={exec_h} exceeds policy "
                            f"action chunk length={chunk_len} (robot {id}). "
                            f"Lower sparse_execution_horizon to <= {chunk_len} "
                            f"(loaded ckpt horizon), or retrain with a longer "
                            f"sparse_action_horizon."
                        )
                    if use_hist_stiffness:
                        stiff_field = np.asarray(
                            floored_by_id[id], dtype=np.float64
                        ).reshape(-1)
                    else:
                        stiff_field = _stiffness_6x6n_to_per_step(
                            outputs_ts_stiffnesses[id]
                        )
                    fields = {
                        "pose7": outputs_ts_targets[id],
                        "nominal_pose7": outputs_ts_nominal_targets[id],
                        "stiffness": stiff_field,
                        "eoat": (
                            outputs_eoat[id] if outputs_eoat is not None else None
                        ),
                    }
                    blended = blend_pose_chunk(
                        pose_ensemblers[id], start_step, fields, exec_h
                    )
                    outputs_ts_targets[id] = blended["pose7"]
                    outputs_ts_nominal_targets[id] = blended["nominal_pose7"]
                    if use_hist_stiffness:
                        outputs_ts_stiffnesses[id] = rebuild_hist_stiffness(
                            blended["nominal_pose7"],
                            blended["pose7"],
                            blended["stiffness"],
                        )
                    else:
                        outputs_ts_stiffnesses[id] = _stiffness_per_step_to_6x6n(
                            blended["stiffness"]
                        )
                    if outputs_eoat is not None and "eoat" in blended:
                        outputs_eoat[id] = blended["eoat"]
                if r4_pose_ensemblers is not None and mold_runtime is not None:
                    from surface.labels.fixb_labels import Rp_to_pose7 as _Rp_to_pose7
                    from surface.labels.fixb_labels import pose7_to_Rp as _pose7_to_Rp
                    from surface.policy.pose_ensemble import apply_blended_carry

                    if r4_jump_guard is not None:
                        sent = np.asarray(outputs_ts_targets[0], dtype=np.float64).reshape(-1, 7)
                        nxt = r4_pose_ensemblers[0].pose_at(start_step + len(sent))
                        rows = sent if nxt is None else np.vstack([sent, np.asarray(nxt, dtype=np.float64)])
                        rot, pos = _pose7_to_Rp(rows)
                        n_before = len(r4_jump_guard.holds)
                        x_g, R_g, _, aborted = r4_jump_guard.apply(pos, rot)
                        for row in r4_jump_guard.holds[n_before:]:
                            ep_jump_holds.append(row)
                            text = (
                                f"[jump-guard] {'ABORT' if row['abort'] else 'hold'} "
                                f"h={horizon_count} blended step {row['step']} "
                                f"pos {row['pos_mm']:.1f} mm rot {row['rot_deg']:.1f} deg "
                                f"run {row['run']}"
                            )
                            if row["abort"]:
                                print_red(text)
                            else:
                                print_yellow(text)
                        n_exec = min(int(x_g.shape[0]), len(sent))
                        if n_exec == 0:
                            r4_jump_abort = True
                            ep_jump_aborted = True
                            break
                        guarded = _Rp_to_pose7(R_g[:n_exec], x_g[:n_exec])
                        nominal = np.asarray(
                            outputs_ts_nominal_targets[0], dtype=np.float64
                        ).reshape(-1, 7)[:n_exec]
                        held = ~np.all(np.isclose(guarded, sent[:n_exec]), axis=1)
                        if np.any(held):
                            nominal = np.array(nominal, copy=True)
                            nominal[held] = guarded[held]
                        outputs_ts_targets[0] = guarded
                        outputs_ts_nominal_targets[0] = nominal
                        outputs_ts_stiffnesses[0] = outputs_ts_stiffnesses[0][:, : 6 * n_exec]
                        if outputs_eoat is not None:
                            outputs_eoat[0] = np.asarray(outputs_eoat[0])[:n_exec]
                        for robot_id in id_list:
                            raw_k, floored_k = stiffness_trace[robot_id]
                            stiffness_trace[robot_id] = (raw_k[:n_exec], floored_k[:n_exec])
                        exec_h = n_exec
                        if aborted:
                            r4_jump_abort = True
                            ep_jump_aborted = True
                    first = np.asarray(outputs_ts_targets[0][0], dtype=np.float64)
                    last = np.asarray(outputs_ts_targets[0][-1], dtype=np.float64)
                    ends, places = _pose7_to_Rp(np.stack([first, last]))
                    if prev_seam_x is not None:
                        dx = float(np.linalg.norm(places[0] - prev_seam_x) * 1e3)
                        rel = prev_seam_R.T @ ends[0]
                        ang = float(
                            np.degrees(
                                np.linalg.norm(Rotation.from_matrix(rel).as_rotvec())
                            )
                        )
                        ep_seam_mm.append(dx)
                        ep_seam_deg.append(ang)
                    prev_seam_x = places[1].copy()
                    prev_seam_R = ends[1].copy()
                    apply_blended_carry(
                        mold_runtime,
                        outputs_ts_targets[0],
                        outputs_ts_nominal_targets[0],
                        mold_T_fixture_from_base,
                    )
            else:
                for id in id_list:
                    outputs_ts_targets[id] = outputs_ts_targets[id][:exec_h, :]
                    outputs_ts_nominal_targets[id] = outputs_ts_nominal_targets[id][
                        :exec_h, :
                    ]
                    outputs_ts_stiffnesses[id] = outputs_ts_stiffnesses[id][
                        :, : 6 * exec_h
                    ]
                    if outputs_eoat is not None:
                        outputs_eoat[id] = outputs_eoat[id][:exec_h, :]
                    if use_hist_stiffness:
                        outputs_ts_stiffnesses[id] = rebuild_hist_stiffness(
                            outputs_ts_nominal_targets[id],
                            outputs_ts_targets[id],
                            floored_by_id[id][:exec_h],
                        )
            vt_clamp_report = {}
            if _vt_clamp_applies(mold_runtime, r4vt, mold_run_type):
                for id in id_list:
                    clamped_nominal, clamped_vt, clamped_k, report = _clamp_sent_vt(
                        mold_runtime,
                        outputs_ts_nominal_targets[id],
                        outputs_ts_targets[id],
                        outputs_ts_stiffnesses[id],
                        obs_raw[f"ts_pose_fb_{id}"][-1],
                        mold_T_fixture_from_base,
                    )
                    outputs_ts_nominal_targets[id] = clamped_nominal
                    outputs_ts_targets[id] = clamped_vt
                    outputs_ts_stiffnesses[id] = clamped_k
                    vt_clamp_report[id] = report
                    _print_vt_clamp(report)
            timestamps = timestamps[:exec_h]
            for id in id_list:
                raw_k, floored_k = stiffness_trace[id]
                stiffness_trace[id] = (raw_k[:exec_h], floored_k[:exec_h])
                print(
                    "[stiffness] "
                    f"raw {np.array2string(stiffness_trace[id][0], precision=0, floatmode='fixed')} "
                    f"floored {np.array2string(stiffness_trace[id][1], precision=0, floatmode='fixed')}"
                )
                _k_limit = press_stiffness_limit()
                if _k_limit is not None and np.any(
                    np.asarray(stiffness_trace[id][0]) > _k_limit + 1.0
                ):
                    print(
                        f"[stiffness] press {np.max(stiffness_trace[id][0]):.0f} "
                        f"-> {_k_limit:.0f} N/m",
                        flush=True,
                    )

            if control_para["enable_control_log"] and log is not None:
                log_horizon(
                    log=log,
                    horizon_count=horizon_count,
                    id_list=id_list,
                    exe_horizon=exec_h,
                    outputs_ts_targets=outputs_ts_targets,
                    outputs_ts_nominal_targets=outputs_ts_nominal_targets,
                    outputs_ts_stiffnesses=outputs_ts_stiffnesses,
                    timestamps=timestamps,
                    action_start_time_s=action_start_time_s,
                    obs_raw=obs_raw,
                    env=env,
                    controller=controller,
                    obs_task=obs_task,
                    shape_meta=shape_meta,
                    log_policy_vision=control_para["log_policy_vision"],
                    scan_encoder_stats=scan_encoder_stats,
                    stiffness_trace=stiffness_trace,
                    vt_clamp_report=vt_clamp_report,
                    raw_action=getattr(controller, "last_raw_action", None),
                )
                if gt_replay is not None:
                    exe = min(exec_h, outputs_ts_targets[0].shape[0])
                    demo_idx = np.asarray(gt_replay.windows[gt_replay.k][:exe], dtype=np.int64)
                    demo_pose = gt_replay.demo[demo_idx]
                    if mold_T_fixture_from_base is not None:
                        demo_pose = pose7_change_frame(
                            demo_pose, np.linalg.inv(mold_T_fixture_from_base)
                        )
                    log[f"horizon_{horizon_count}"]["action"].create_dataset(
                        "ts_demo_0", data=np.asarray(demo_pose, dtype=np.float64)
                    )

            action_start_time_s = env.current_hardware_time_s

            if tcp_offset_mm:
                # The log keeps the blade-frame targets. The arm's TCP is the pendant.
                outputs_ts_targets[0] = _shift_pose7(outputs_ts_targets[0], -tcp_offset_mm)
                outputs_ts_nominal_targets[0] = _shift_pose7(
                    outputs_ts_nominal_targets[0], -tcp_offset_mm
                )

            if os.environ.get("UMIFT_V4_FIELD", "").strip().lower() in ("1", "true", "yes", "on"):
                from surface.backends.hardware.v4_field_runtime import (
                    DECODE_FIELD_MAX_DEG,
                    cap_press_force,
                    cap_virtual_target_depth,
                    field_normal_angle,
                    packer_ready,
                )

                # The ensembled nominal can leave the contact face. The follow
                # frame was built at the measured TCP, so the limit uses that.
                _tcp = np.asarray(obs_raw["ts_pose_fb_0"][-1], dtype=np.float64).reshape(-1)[:3]
                _nom = np.asarray(outputs_ts_nominal_targets[0][0, :3], dtype=np.float64)
                _vt_mm = os.environ.get("UMIFT_VT_MAX_DEPTH_MM", "").strip()
                if _vt_mm:
                    _capped, _n_fired, _raw_depth = cap_virtual_target_depth(
                        outputs_ts_targets[0], _tcp, float(_vt_mm) / 1000.0
                    )
                    outputs_ts_targets[0] = _capped
                    if _n_fired:
                        print(
                            f"[vt-depth] capped {_n_fired} steps, "
                            f"raw {_raw_depth * 1000:.0f} mm -> {float(_vt_mm):.0f} mm",
                            flush=True,
                        )
                _press = os.environ.get("UMIFT_PRESS_FORCE_MAX_N", "").strip()
                if _press:
                    from surface.backends.hardware.mold_aware_runtime import clip_press_stiffness

                    _k = clip_press_stiffness(
                        np.asarray(stiffness_trace[0][0], dtype=np.float64).reshape(-1)
                    )
                    _capped, _n_fired, _raw_f = cap_press_force(
                        outputs_ts_targets[0],
                        _tcp,
                        _k,
                        float(_press),
                    )
                    outputs_ts_targets[0] = _capped
                    if _n_fired:
                        print(
                            f"[press] capped {_n_fired} steps, "
                            f"raw {_raw_f:.0f} N -> {float(_press):.0f} N",
                            flush=True,
                        )
                        if use_hist_stiffness:
                            from surface.backends.hardware.mold_aware_runtime import rebuild_hist_stiffness

                            outputs_ts_stiffnesses[0] = rebuild_hist_stiffness(
                                outputs_ts_nominal_targets[0],
                                outputs_ts_targets[0],
                                _k[: outputs_ts_targets[0].shape[0]],
                            )
                _ang_tcp = field_normal_angle(_tcp)
                _ang_nom = field_normal_angle(_nom)
                print(
                    f"[v4] ready {packer_ready()} decode vs field at TCP {_ang_tcp:.1f} deg "
                    f"(nominal {_ang_nom:.1f} deg)",
                    flush=True,
                )
                if _ang_tcp > float(DECODE_FIELD_MAX_DEG):
                    raise RuntimeError(
                        f"decode normal is {_ang_tcp:.1f} deg from the field normal "
                        f"at the TCP (limit {float(DECODE_FIELD_MAX_DEG):.0f}); not sending"
                    )

            if len(id_list) == 1:
                outputs_ts_targets = outputs_ts_targets[0].T  # N x 7 to 7 x N
                outputs_ts_stiffnesses = outputs_ts_stiffnesses[0]
                if outputs_eoat is not None:
                    outputs_eoat = outputs_eoat[0].T  # N x 2 to 2 x N
            else:
                outputs_ts_targets = np.hstack(
                    outputs_ts_targets
                ).T  # 2 x N x 7 to 14 x N
                if outputs_eoat is not None:
                    outputs_eoat = np.hstack(outputs_eoat).T  # 2 x N x 2 to 4 x N
                outputs_ts_stiffnesses = np.vstack(
                    outputs_ts_stiffnesses
                )  # 6 x (6xN) to 12 x (6xN)

            if os.environ.get("UMIFT_R1REL_LOCAL") == "1":
                from surface.backends.hardware.r1rel_local import (
                    assert_decode_matches_clamp,
                    clamp_inward_normal,
                    last_decode_rotation,
                )

                R_dec = last_decode_rotation()
                if R_dec is None or mold_T_fixture_from_base is None:
                    raise RuntimeError(
                        "r1rel_local follow frame is unavailable; not sending"
                    )
                # The ensembled nominal can leave the contact face. The follow
                # frame was built at the measured TCP, so the normal check uses that.
                tcp_xyz = np.asarray(
                    obs_raw["ts_pose_fb_0"][-1], dtype=np.float64
                ).reshape(-1)[:3]
                n_clamp = None
                if mold_runtime is not None:
                    Tfix = np.asarray(mold_T_fixture_from_base, dtype=np.float64)
                    p_fix = Tfix[:3, :3] @ tcp_xyz + Tfix[:3, 3]
                    n_clamp = clamp_inward_normal(mold_runtime.field, p_fix)
                from surface.backends.hardware.r1rel_guards import (
                    field_type_name,
                    note_clamp_refusal,
                    obs_force_n,
                    refusal_angle_deg,
                    refusal_decision,
                )

                try:
                    ang = assert_decode_matches_clamp(
                        R_dec,
                        tcp_xyz,
                        mold_T_fixture_from_base,
                        n_clamp,
                    )
                except RuntimeError as exc:
                    clamp_refusal_streak += 1
                    angle = refusal_angle_deg(exc)
                    stop = refusal_decision(clamp_refusal_streak) == "abort"
                    note_clamp_refusal(
                        episode_log_path,
                        horizon_count,
                        angle,
                        field_type_name(
                            None if mold_runtime is None else mold_runtime.field
                        ),
                        obs_force_n(obs_raw),
                        env.current_hardware_time_s,
                        stop=stop,
                    )
                    print_yellow(
                        f"[r1rel] clamp refusal h={horizon_count} "
                        f"{angle if angle is not None else 'n/a'} deg. "
                        "Holding the previous command."
                    )
                    if stop:
                        print_red(
                            "[r1rel] 3 clamp refusals; ending the episode"
                        )
                        ep_n_safety_stops += 1
                        ep_safety_reasons.append("clamp_normal_abort")
                        break
                    time.sleep(max(0.0, execution_duration_s))
                    continue
                clamp_refusal_streak = 0
                print(f"[r1rel] decode vs clamp normal {ang:.1f} deg")
                from surface.backends.hardware.cmd_base import note_sent_targets

                note_sent_targets(
                    outputs_ts_nominal_targets,
                    outputs_ts_targets,
                    (timestamps + action_start_time_s) * 1000,
                )

            env.schedule_controls(
                pose7_cmd=outputs_ts_targets,
                eoat_cmd=outputs_eoat,
                stiffness_matrices_6x6=outputs_ts_stiffnesses,
                timestamps=(timestamps + action_start_time_s) * 1000,
            )

            # # log the truncated action
            # horizon_log = log.create_group(f"horizon_{horizon_count}")
            # horizon_log.create_dataset("ts_targets", data=outputs_ts_targets)
            # horizon_log.create_dataset("timestamps", data=timestamps * 1000)
            # horizon_log.create_dataset("ts_stiffnesses", data=outputs_ts_stiffnesses)
            # horizon_log.create_dataset(
            #     "timestamps_s", data=timestamps + action_start_time_s
            # )
            if gt_replay is not None:
                if gt_meas_pose is not None:
                    gt_replay.note_tcp(gt_meas_pose)
                gt_replay.advance()
            if raw_pose is not None:
                raw_pose.advance()
            horizon_count += 1
            if r4_jump_abort:
                print_red("[jump-guard] aborting episode")
                from surface.backends.hardware.r1rel_guards import (
                    obs_force_n,
                    record_abort,
                )

                record_abort(
                    episode_log_path,
                    "jump_guard",
                    obs_force_n(obs_raw),
                    env.current_hardware_time_s,
                )
                break

            if control_para["pausing_mode"]:
                c = input("Press Enter to start the next horizon. q to quit.")
                if c == "q":
                    break

            time_s = env.current_hardware_time_s
            sleep_duration_s = horizon_initial_time_s + execution_duration_s - time_s

            printOrNot(vbs_h1, "sleep_duration_s", sleep_duration_s)
            time.sleep(max(0, sleep_duration_s))

            if not control_para["pausing_mode"]:
                # only check duration when not in pausing mode
                elapsed_s = time_s - episode_initial_time_s
                if elapsed_s > control_para["max_duration_s"]:
                    printOrNot(
                        vbs_h1,
                        f"Episode cutoff: {elapsed_s:.1f}s > "
                        f"max_duration_s={control_para['max_duration_s']}",
                    )
                    break

        if scan_monitor is not None:
            print(scan_monitor.summary())
        printOrNot(vbs_h1, "End of episode.")
        if gt_replay is not None:
            err = gt_replay.error_summary()
            if err["n"] == 0:
                print("[gt-replay] TCP vs demo: no samples")
            else:
                print(
                    "[gt-replay] TCP vs demo: "
                    f"n={err['n']} "
                    f"median {err['pos_median_mm']:.2f} mm "
                    f"p95 {err['pos_p95_mm']:.2f} mm, "
                    f"median {err['rot_median_deg']:.2f} deg "
                    f"p95 {err['rot_p95_deg']:.2f} deg"
                )
            print(
                f"[gt-replay] holds={ep_n_holds} aborts={ep_n_safety_stops}"
            )
        finished_episode_id = episode_id
        finished_rollout_id = rollout_id
        finished_episode_log_path = episode_log_path
        episode_id += 1

        env.stop_saving_data()

        cam_info = None
        if cam_rec is not None:
            try:
                if isinstance(env, ManipServerLayupEnv):
                    env.set_wrist_raw_rgb_sink(None)
                cam_info = cam_rec.stop()
                saved = (
                    f"[rollout-cam] saved wrist_frames={cam_info['wrist_frames']} "
                    f"orbbec_frames={cam_info['orbbec_frames']} "
                    f"dir={cam_rec.out_dir}"
                )
                if (
                    cam_info["wrist_frames"] == 0
                    or cam_info["orbbec_frames"] == 0
                ):
                    print_red(saved)
                else:
                    print(saved)
            except Exception as exc:
                print_red(f"[rollout-cam] stop failed: {exc}")
            cam_rec = None

        try:
            from surface.backends.hardware.results_table import record_finished_episode

            record_finished_episode(finished_episode_log_path)
        except Exception as exc:
            print_red(f"[results] {exc}")

        journal = {
            "rollout_id": finished_rollout_id,
            "episode_id": int(finished_episode_id),
            "ckpt_path": pipeline_para["ckpt_path"],
            "mold_run_type": mold_run_type,
            "mold_aware_dry_run": bool(mold_runtime.dry_run) if mold_runtime else None,
            "set_depth_to_zero": bool(control_para["set_depth_to_zero"]),
            "slow_down_factor": float(control_para["slow_down_factor"]),
            "scale_obs_windows_by_slow_down": bool(
                control_para.get("scale_obs_windows_by_slow_down", False)
            ),
            "sparse_execution_horizon": int(control_para["sparse_execution_horizon"]),
            "enable_ensemble_chunking": bool(
                control_para.get("enable_ensemble_chunking", False)
            ),
            "ensemble_decay_m": float(control_para.get("ensemble_decay_m", 0.0)),
            "ensemble_mode": "action_blend" if r4vt else "pose",
            "decode_dt_s": float(
                sparse_action_down_sample_steps
                * p_timestep_s
                * (1.0 if r4vt else control_para["slow_down_factor"])
            ),
            "horizons": horizon_banner,
            "control_log": finished_episode_log_path,
            "camera_hz_expected": CAMERA_HZ,
            "stiffness_floor_enabled": stiffness_floor is not None,
            "stiffness_floor_n_per_m": (
                None if stiffness_floor is None else float(stiffness_floor)
            ),
        }
        if gt_replay is not None:
            journal["mode"] = "gt_replay"
            journal["gt_replay_episode"] = int(gt_replay.episode)
            journal["n_holds"] = int(ep_n_holds)
            journal["n_aborts"] = int(ep_n_safety_stops)
        if r4vt:
            journal["n_jump_holds"] = int(
                sum(1 for row in ep_jump_holds if not row["abort"])
            )
            journal["jump_aborted"] = bool(ep_jump_aborted)
        if mold_runtime is not None:
            journal["max_distance_from_mesh_m"] = float(
                mold_runtime.limits.max_distance_from_mesh_m
            )
            journal["enable_tilt_clamp"] = bool(mold_runtime.limits.enable_tilt_clamp)
            journal["enable_rot_rate_clamp"] = bool(
                mold_runtime.limits.enable_rot_rate_clamp
            )
            journal["enable_mesh_jump_hold"] = bool(
                mold_runtime.limits.enable_mesh_jump_hold
            )
            if r4vt:
                journal["enable_delta_n_floor"] = bool(
                    mold_runtime.limits.enable_delta_n_floor
                )
                journal["bench_dn_floor_mm"] = float(bench_dn_floor_m * 1e3)
                journal["abort_on_measured_mesh_distance"] = bool(
                    mold_runtime.limits.abort_on_measured_mesh_distance
                )
                journal["max_tcp_penetration_m"] = float(
                    control_para["max_tcp_penetration_m"]
                )
                journal["wrench_hold_n"] = float(control_para["wrench_hold_n"])
                journal["bench_lift_m"] = float(bench_lift_m)
        if cam_info is not None:
            journal["wrist_rate"] = cam_info.get("wrist_rate")
            journal["center_rate"] = cam_info.get("center_rate")
        if mold_runtime is not None and ep_safety_reasons is not None:
            journal["n_safety_stops"] = int(ep_n_safety_stops)
            journal["safety_stop_reasons"] = list(ep_safety_reasons)
        if control_log_folder_path:
            journal_path = Path(control_log_folder_path) / "rollout_log.jsonl"
            append_rollout_journal(journal_path, journal)
            print(f"[rollout-log] {finished_rollout_id} -> {journal_path}")

        # Per-rollout summary (print + save next to control log).
        if mold_runtime is not None:
            summary = summarize_mold_rollout(
                sd=np.asarray(ep_sd, dtype=np.float64),
                force=np.asarray(ep_force, dtype=np.float64),
                tilt=np.asarray(ep_tilt, dtype=np.float64),
                seam_mm=ep_seam_mm,
                seam_deg=ep_seam_deg,
                n_clamp_steps=ep_n_clamp_steps,
                n_action_steps=ep_n_action_steps,
                n_safety_stops=ep_n_safety_stops,
                safety_stop_reasons=ep_safety_reasons,
            )
            summary["rollout_id"] = finished_rollout_id
            summary["episode_id"] = int(finished_episode_id)
            summary["ckpt_path"] = pipeline_para["ckpt_path"]
            summary["mold_run_type"] = mold_run_type
            summary["mold_aware_dry_run"] = bool(mold_runtime.dry_run)
            summary["control_log"] = finished_episode_log_path
            print_mold_rollout_summary(summary, finished_rollout_id)
            summary_path = Path(finished_episode_log_path).with_name(
                f"{finished_rollout_id}_summary.json"
            )
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[mold] summary saved: {summary_path}")
            if log is not None:
                for k, v in summary.items():
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        log.attrs[f"summary_{k}"] = v if v is not None else "null"

        if log_store is not None:
            log_store.close()
            log_store = None
            log = None

        print("Options:")
        print("     c: continue to next episode.")
        print("     r: reset to default pose, then continue.")
        print(
            "     e: layup scan eval (scan+restore now; compare runs in background)."
        )
        print(
            "     s: layup scan eval then quit "
            "(wait for compare; save results next to ckpt)."
        )
        print("     b: reset to default pose, then quit the program.")
        print("     d: move to a dataset start pose, then continue.")
        print("     t: move to the training-mold start pose, then continue.")
        print("     others: quit the program.")
        # Surface any compares that finished during the previous episode.
        layup_eval_results.extend(
            collect_layup_eval_futures(layup_eval_futures, wait=False)
        )
        c = input("Please select an option: ")
        if c in ("e", "s"):
            if right_start_joints is None:
                print(
                    "[layup-eval] Cannot run: right start joints were not "
                    "captured at startup."
                )
            else:
                try:
                    # Save Keyence session next to this rollout's control log,
                    # named with the same rollout ID.
                    fut = run_layup_scan_eval(
                        env=env,
                        episode_id=finished_episode_id,
                        control_para=control_para,
                        right_return_joints=right_start_joints,
                        compare_executor=compare_executor,
                        session_name=f"{finished_rollout_id}_layup",
                        output_dir=Path(control_log_folder_path),
                    )
                    layup_eval_futures.append(fut)
                    print(
                        f"[layup-eval] session will land under "
                        f"{control_log_folder_path}/{finished_rollout_id}_layup/"
                    )
                except Exception as exc:
                    print_red(f"[layup-eval] FAILED: {exc}")
                    print_yellow(
                        "RTDE may still be paused; attempting resume before continuing."
                    )
                    try:
                        env.resume_rtde_control()
                    except Exception as resume_exc:
                        print_red(f"[layup-eval] resume also failed: {resume_exc}")
            if c == "s":
                print(
                    "[layup-eval] Scan queued; waiting for compare, then quitting."
                )
                break
            input("Press Enter to continue.")
        elif c == "r" or c == "b":
            print("Resetting to default pose.")
            home_to_pose7(
                env, id_list, ts_pose_initial, duration_s=5.0, wait=False
            )
        elif c == "c":
            pass
        elif c == "d":
            move_to_dataset_start_pose(
                env,
                id_list,
                dataset_zarr=dataset_start_zarr,
                hardware_config_path=pipeline_para["hardware_config_path"],
            )
        elif c == "t":
            move_to_trainmold_start_pose(
                env,
                id_list,
                hardware_config_path=pipeline_para["hardware_config_path"],
            )
        else:
            print("Quitting the program.")
            break

        if c == "r":
            input("Press Enter to continue.")

        if c == "b":
            input("Press Enter to quit program.")
            break

        print("Continuing to execution.")
    # env.save_whole_episode()
    # env.save_video()
    if layup_eval_futures:
        print(
            f"[layup-eval] Waiting for {len(layup_eval_futures)} background "
            "compare job(s)..."
        )
    layup_eval_results.extend(
        collect_layup_eval_futures(layup_eval_futures, wait=True)
    )
    print_layup_eval_summary(layup_eval_results)
    save_layup_eval_results(ckpt_full_path, layup_eval_results)
    compare_executor.shutdown(wait=True)
    env.cleanup()
    # end of episode
    # # plot


if __name__ == "__main__":
    main()
