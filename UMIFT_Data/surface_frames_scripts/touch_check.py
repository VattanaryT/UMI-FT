#!/usr/bin/env python3
"""Six hover-and-touch checks of the October extrinsics against the v4 field.

Dry-run draws the planned poses and does not command the arm. Run mode moves
the right arm only.

  source /home/boeing/ros2_ws/src/geodude-teleoperation/.venv/bin/activate
  cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames
  export PYTHONPATH="$PWD:$PWD/UMIFT_Data/surface_frames_scripts:$PWD/PyriteConfig:$PYTHONPATH"
  python UMIFT_Data/surface_frames_scripts/touch_check.py --dry-run

  source /home/boeing/keyence_scan_ws/.venv/bin/activate
  cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames
  export PYTHONPATH="$PWD:$PWD/UMIFT_Data/surface_frames_scripts:$PWD/PyriteConfig:$PYTHONPATH"
  python UMIFT_Data/surface_frames_scripts/touch_check.py --run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
_REPO = _SCRIPTS.parents[1]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics
from mold_calib_check import pose7_base_to_fixture, rotvec_to_pose7

FIELD = Path(
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
OCTOBER = _REPO / "PyriteConfig/tasks/umift/layup_workcell_extrinsics.yaml"
# ur5e_wrist_ft.yaml safe_zone, right arm, meters: x, y, z.
BOX = np.array([[-0.5, 0.7], [-0.9, 0.9], [0.235, 0.8]], dtype=np.float64)
ROBOT_IP = "192.168.1.2"
N_POINTS = 6
HOVER_M = 0.020
DESCEND_M = 0.025
HOVER_SPEED = 0.020
DESCEND_SPEED = 0.002
CONTACT_N = 3.0
ABORT_N = 15.0
PORT = 8082


def in_box(point: np.ndarray) -> bool:
    p = np.asarray(point, dtype=np.float64).reshape(3)
    return bool(np.all(p >= BOX[:, 0]) and np.all(p <= BOX[:, 1]))


def spread_indices(points: np.ndarray, k: int) -> np.ndarray:
    """Farthest-point sample. First point is the one nearest the centroid."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) < k:
        raise ValueError(f"need {k} points, got {len(points)}")
    chosen = [int(np.argmin(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    dist = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(k - 1):
        chosen.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.asarray(chosen, dtype=np.int64)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def rotvec_from_matrix(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    return axis / (2.0 * np.sin(angle)) * angle


def tool_rotation(frame: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tool +z points along -n, so the descent direction is the tool axis."""
    n = _unit(normal)
    t1 = np.asarray(frame, dtype=np.float64).reshape(3, 3)[:, 0]
    t1 = _unit(t1 - n * float(np.dot(t1, n)))
    t2 = np.cross(n, t1)
    return np.column_stack([t1, -t2, -n]), n


def plan_point(index: int, foot: np.ndarray, frame: np.ndarray, normal: np.ndarray, T_base_from_fix: np.ndarray) -> dict:
    R_tool, n = tool_rotation(frame, normal)
    foot = np.asarray(foot, dtype=np.float64).reshape(3)
    hover_fix = foot + HOVER_M * n
    end_fix = hover_fix - DESCEND_M * n
    R_bf = np.asarray(T_base_from_fix, dtype=np.float64)[:3, :3]
    t_bf = np.asarray(T_base_from_fix, dtype=np.float64)[:3, 3]
    hover_base = R_bf @ hover_fix + t_bf
    end_base = R_bf @ end_fix + t_bf
    R_base = R_bf @ R_tool
    pose = np.concatenate([hover_base, rotvec_from_matrix(R_base)])
    end_pose = np.concatenate([end_base, pose[3:]])
    return {
        "index": index,
        "foot": foot,
        "normal": n,
        "R_fix": R_tool,
        "hover_fix": hover_fix,
        "hover_base": hover_base,
        "end_base": end_base,
        "hover_pose": pose,
        "end_pose": end_pose,
        "in_box": in_box(hover_base) and in_box(end_base),
    }


def load_surface(path: Path = FIELD):
    data = np.load(path)
    apron = np.asarray(data["is_apron"], dtype=bool)
    keep = ~apron
    return (
        np.asarray(data["vertices"], dtype=np.float64)[keep],
        np.asarray(data["normals"], dtype=np.float64)[keep],
        np.asarray(data["frames"], dtype=np.float64)[keep],
    )


def plan_touches(vertices, normals, frames, T_base_from_fix) -> list[dict]:
    idx = spread_indices(vertices, N_POINTS)
    return [
        plan_point(i, vertices[j], frames[j], normals[j], T_base_from_fix)
        for i, j in enumerate(idx)
    ]


def signed_mm(point: np.ndarray, vertices: np.ndarray, normals: np.ndarray) -> float:
    delta = np.asarray(vertices, dtype=np.float64) - np.asarray(point, dtype=np.float64).reshape(3)
    j = int(np.argmin(np.einsum("ij,ij->i", delta, delta)))
    return float(np.dot(point.reshape(3) - vertices[j], normals[j]) * 1e3)


def _self_check() -> None:
    foot = np.array([0.1, 0.0, 0.4])
    frame = np.eye(3)
    plan = plan_point(0, foot, frame, frame[:, 2], np.eye(4))
    assert np.allclose(plan["hover_fix"], foot + np.array([0.0, 0.0, HOVER_M]))
    assert np.allclose(plan["end_base"] - plan["hover_base"], [0.0, 0.0, -DESCEND_M])
    assert abs(float(np.dot(plan["R_fix"][:, 2], plan["normal"])) + 1.0) < 1e-9
    assert plan["in_box"]
    assert not in_box(np.array([2.0, 0.0, 0.4]))
    pts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
        dtype=np.float64,
    )
    assert len(set(spread_indices(pts, 6).tolist())) == 6


def _print_plans(plans: list[dict]) -> None:
    for plan in plans:
        p = plan["hover_base"]
        flag = "in box" if plan["in_box"] else "OUTSIDE BOX"
        print(
            f"  {plan['index']}  hover base m {p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}  {flag}",
            flush=True,
        )


def dry_run(plans: list[dict], field_path: Path, extrinsics) -> int:
    import viser
    from mold_calib_viser import _add_pose_frame, mesh_from_field

    server = viser.ViserServer(host="0.0.0.0", port=PORT)
    server.scene.add_frame("/fixture", axes_length=0.08, axes_radius=0.003)
    server.scene.add_mesh_trimesh("/mold", mesh_from_field(field_path))
    T = extrinsics.T_fixture_from_right_base
    _add_pose_frame(server, "/right_base", T[:3, :3], T[:3, 3], 0.12, "right_base")
    segs = []
    for plan in plans:
        name = f"/verify/{plan['index']}"
        _add_pose_frame(server, name, plan["R_fix"], plan["hover_fix"], 0.04, f"hover {plan['index']}")
        segs.append(np.stack([plan["foot"], plan["hover_fix"]]))
    server.scene.add_line_segments(
        "/verify/normals",
        points=np.stack(segs),
        colors=(255, 120, 0),
        thickness=0.002,
    )
    print(f"viser http://127.0.0.1:{int(server.get_port())}")
    print("Dry-run. This process does not move the arm. Ctrl-C closes it.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0


def _force_n(recv) -> float:
    wrench = np.asarray(recv.getActualTCPForce(), dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(wrench[:3]))


def _speed_m_s(recv) -> float:
    vel = np.asarray(recv.getActualTCPSpeed(), dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(vel[:3]))


class MoveAbort(RuntimeError):
    pass


def _stop(ctrl) -> None:
    ctrl.stopL(2.0)


def move_to(ctrl, recv, pose: np.ndarray, speed: float, stop_n: float | None) -> str:
    if speed - 1e-9 > max(HOVER_SPEED, DESCEND_SPEED):
        raise MoveAbort(f"speed cap {speed} m/s")
    pose = np.asarray(pose, dtype=np.float64).reshape(6)
    now = np.asarray(recv.getActualTCPPose(), dtype=np.float64).reshape(6)
    if not in_box(now[:3]) or not in_box(pose[:3]):
        raise MoveAbort("TCP or target is outside the workspace box")
    if not ctrl.moveL(pose.tolist(), float(speed), 0.05, True):
        raise MoveAbort("moveL rejected")
    deadline = time.time() + 180.0
    try:
        while time.time() < deadline:
            force = _force_n(recv)
            if force > ABORT_N:
                _stop(ctrl)
                raise MoveAbort(f"|F| {force:.1f} N")
            if stop_n is not None and force > stop_n:
                _stop(ctrl)
                return "force"
            speed_now = _speed_m_s(recv)
            if speed_now > speed * 1.25 + 0.002:
                _stop(ctrl)
                raise MoveAbort(f"speed {speed_now * 1e3:.1f} mm/s")
            cur = np.asarray(recv.getActualTCPPose(), dtype=np.float64).reshape(6)
            if np.linalg.norm(cur[:3] - pose[:3]) < 5e-4 and speed_now < 1e-3:
                _stop(ctrl)
                return "arrived"
            time.sleep(0.02)
        _stop(ctrl)
        raise MoveAbort("move timed out")
    except MoveAbort:
        _stop(ctrl)
        raise


def _fixture_xyz(recv, T_fixture_from_base) -> np.ndarray:
    tcp6 = np.asarray(recv.getActualTCPPose(), dtype=np.float64).reshape(6)
    pose = pose7_base_to_fixture(rotvec_to_pose7(tcp6), T_fixture_from_base).reshape(7)
    return pose[:3]


def run_touches(plans, vertices, normals, T_fixture_from_base) -> int:
    if not all(plan["in_box"] for plan in plans):
        print("Refusing to move. A hover or a descent end is outside the workspace box.")
        return 1
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface

    print("Right arm only. Ctrl-C during the pause aborts before the first move.", flush=True)
    for left in range(3, 0, -1):
        print(f"  {left}", flush=True)
        time.sleep(1.0)
    recv = RTDEReceiveInterface(ROBOT_IP)
    ctrl = RTDEControlInterface(ROBOT_IP)
    errors = []
    hover_pose = None
    try:
        for plan in plans:
            force = _force_n(recv)
            print(f"point {plan['index']}  |F| {force:.2f} N before the move", flush=True)
            if force > ABORT_N:
                raise MoveAbort(f"point {plan['index']} |F| is already {force:.1f} N")
            move_to(ctrl, recv, plan["hover_pose"], HOVER_SPEED, None)
            hover_pose = plan["hover_pose"]
            reason = move_to(ctrl, recv, plan["end_pose"], DESCEND_SPEED, CONTACT_N)
            xyz = _fixture_xyz(recv, T_fixture_from_base)
            err = signed_mm(xyz, vertices, normals)
            force = _force_n(recv)
            errors.append(err)
            print(
                f"point {plan['index']}  normal error {err:+.2f} mm  {reason}  |F| {force:.2f} N",
                flush=True,
            )
            move_to(ctrl, recv, hover_pose, HOVER_SPEED, None)
            hover_pose = None
    except MoveAbort as exc:
        print(f"ABORT {exc}", flush=True)
        if hover_pose is not None:
            try:
                move_to(ctrl, recv, hover_pose, HOVER_SPEED, None)
            except Exception as retract_exc:
                print(f"retract failed: {retract_exc}", flush=True)
                try:
                    _stop(ctrl)
                except Exception:
                    pass
        return 1
    finally:
        try:
            _stop(ctrl)
            ctrl.disconnect()
            recv.disconnect()
        except Exception:
            pass
    rms = float(np.sqrt(np.mean(np.square(errors))))
    print(f"RMS {rms:.2f} mm  over {len(errors)} points", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    _self_check()
    if not OCTOBER.is_file():
        print(f"October extrinsics missing: {OCTOBER}", file=sys.stderr)
        return 1
    extrinsics = load_workcell_extrinsics(str(OCTOBER))
    vertices, normals, frames = load_surface()
    plans = plan_touches(vertices, normals, frames, extrinsics.T_right_base_from_fixture)
    print(f"field: {FIELD}")
    print(f"extrinsics: {extrinsics.path}")
    _print_plans(plans)
    if args.dry_run:
        return dry_run(plans, FIELD, extrinsics)
    return run_touches(plans, vertices, normals, extrinsics.T_fixture_from_right_base)


if __name__ == "__main__":
    raise SystemExit(main())
