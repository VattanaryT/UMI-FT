#!/usr/bin/env python3
"""Six hover-and-touch checks of the October extrinsics against the v4 field.

The calibration viewer is port 8083, in the right-arm base frame. --dry-run
does not open RTDE. --dry-run --arm streams the TCP and does not move.
--run moves the right arm.

pyrite has numpy and open3d. It does not have viser, trimesh, rtde_control,
or rtde_receive. The rollout runner reaches the arm through manip_server_pybind,
which starts the whole control server. This script uses viser from the geodude
venv and a keyence helper process for RTDE.

  source /home/boeing/ros2_ws/src/geodude-teleoperation/.venv/bin/activate
  cd /home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames
  export PYTHONPATH="$PWD:$PWD/surface:$PWD/PyriteConfig:$PYTHONPATH"
  python surface/backends/hardware/touch_check.py --dry-run --arm
  python surface/backends/hardware/touch_check.py --run

--field and --extrinsics default to the v4 field and the October extrinsics.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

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
# Stop when the change from the hover mean, along the outward normal, exceeds this.
# ur5e_wrist_ft.yaml FORCE_MODE_UR reads the same getActualTCPForce value.
STOP_N = 5.0
ABORT_N = 15.0
TARE_S = 0.5
PORT = 8083
KEYENCE_PY = Path("/home/boeing/keyence_scan_ws/.venv/bin/python")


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
        "R_base": R_base,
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
    normal = np.array([0.0, 0.0, 1.0])
    assert normal_delta(np.array([0.0, 0.0, 4.9]), np.zeros(3), normal) < STOP_N
    assert normal_delta(np.array([0.0, 0.0, -5.1]), np.zeros(3), normal) > STOP_N
    assert normal_delta(np.array([9.0, 0.0, 0.0]), np.zeros(3), normal) < STOP_N


def _print_plans(plans: list[dict]) -> None:
    for plan in plans:
        p = plan["hover_base"]
        flag = "in box" if plan["in_box"] else "OUTSIDE BOX"
        print(
            f"  {plan['index']}  hover base m {p[0]:+.4f} {p[1]:+.4f} {p[2]:+.4f}  {flag}",
            flush=True,
        )


def rotvec_to_wxyz(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(rotvec))
    quat = np.zeros(4, dtype=np.float64)
    quat[0] = np.cos(angle / 2.0)
    if angle > 1e-12:
        quat[1:] = np.sin(angle / 2.0) * (rotvec / angle)
    return quat


def _base_mesh(path: Path, T_base_from_fix: np.ndarray):
    import trimesh

    data = np.load(path)
    vertices = np.asarray(data["vertices"], dtype=np.float64)
    faces = np.asarray(data["faces"])
    rotation = np.asarray(T_base_from_fix, dtype=np.float64)[:3, :3]
    origin = np.asarray(T_base_from_fix, dtype=np.float64)[:3, 3]
    placed = (rotation @ vertices.T).T + origin
    mesh = trimesh.Trimesh(vertices=placed, faces=faces, process=False)
    mesh.visual.face_colors = np.tile(
        np.array([180, 180, 180, 255], dtype=np.uint8), (len(faces), 1)
    )
    return mesh


def _frame(server, name: str, rotation: np.ndarray, point: np.ndarray, length: float, label: str):
    point = np.asarray(point, dtype=np.float64).reshape(3)
    server.scene.add_frame(
        name,
        axes_length=length,
        axes_radius=length * 0.06,
        position=tuple(point.tolist()),
        wxyz=tuple(rotvec_to_wxyz(rotvec_from_matrix(rotation)).tolist()),
    )
    server.scene.add_label(
        name + "/label",
        label,
        position=(float(point[0]), float(point[1]) - 0.02, float(point[2])),
    )


def open_viewer(plans: list[dict], field_path: Path, T_base_from_fix: np.ndarray):
    import viser

    server = viser.ViserServer(host="0.0.0.0", port=PORT)
    server.scene.add_frame("/right_base", axes_length=0.08, axes_radius=0.003)
    server.scene.add_mesh_trimesh("/mold", _base_mesh(field_path, T_base_from_fix))
    tcp = server.scene.add_frame("/tcp", axes_length=0.05, axes_radius=0.002)
    segs = []
    for plan in plans:
        _frame(
            server,
            f"/verify/{plan['index']}",
            plan["R_base"],
            plan["hover_base"],
            0.04,
            f"hover {plan['index']}",
        )
        segs.append(np.stack([plan["hover_base"], plan["end_base"]]))
    server.scene.add_line_segments(
        "/verify/descents",
        points=np.stack(segs),
        colors=(255, 120, 0),
        thickness=0.002,
    )
    print(f"viser http://127.0.0.1:{int(server.get_port())}")
    return server, tcp


def mark_contact(server, index: int, point: np.ndarray, err_mm: float) -> None:
    point = np.asarray(point, dtype=np.float64).reshape(3)
    server.scene.add_icosphere(
        f"/touches/{index}",
        radius=0.006,
        color=(40, 170, 70),
        position=tuple(point.tolist()),
    )
    server.scene.add_label(
        f"/touches/{index}/label",
        f"{err_mm:+.2f} mm",
        position=(float(point[0]), float(point[1]) - 0.012, float(point[2])),
    )


_RTDE_CHILD = r"""
import json, sys
from rtde_receive import RTDEReceiveInterface
ip, mode = sys.argv[1], sys.argv[2]
recv = RTDEReceiveInterface(ip)
ctrl = None
if mode == "run":
    from rtde_control import RTDEControlInterface
    ctrl = RTDEControlInterface(ip)
for line in sys.stdin:
    cmd = json.loads(line)
    op = cmd["op"]
    if op == "pose":
        out = list(recv.getActualTCPPose())
    elif op == "force":
        out = list(recv.getActualTCPForce())
    elif op == "speed":
        out = list(recv.getActualTCPSpeed())
    elif op == "movel":
        out = bool(ctrl.moveL(cmd["pose"], float(cmd["speed"]), 0.05, True))
    elif op == "stopl":
        if ctrl is not None:
            ctrl.stopL(2.0)
        out = True
    elif op == "quit":
        break
    else:
        out = None
    print(json.dumps(out), flush=True)
if ctrl is not None:
    ctrl.stopL(2.0)
    ctrl.disconnect()
recv.disconnect()
"""


def normal_delta(force: np.ndarray, baseline: np.ndarray, normal: np.ndarray) -> float:
    delta = np.asarray(force, dtype=np.float64).reshape(3) - np.asarray(baseline, dtype=np.float64).reshape(3)
    axis = _unit(normal)
    return abs(float(np.dot(delta, axis)))


def rtde_busy() -> str | None:
    """A second client on the controller drops the RTDE connection already there."""
    listed = subprocess.run(
        ["ss", "-H", "-tn", "dst", ROBOT_IP],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in listed.stdout.splitlines():
        if "ESTAB" in line:
            return line.strip()
    procs = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=False)
    for line in procs.stdout.splitlines():
        if "touch_check.py" in line:
            continue
        if any(name in line for name in (
            "umift_env_runner.py",
            "manip_server",
            "torque_backend.py",
        )):
            return line.strip()
    return None


class _Arm:
    """RTDE in the keyence interpreter. control=False never constructs a control interface."""

    def __init__(self, control: bool):
        holder = rtde_busy()
        if holder:
            raise MoveAbort(f"refusing to start, RTDE is already in use: {holder}")
        if not KEYENCE_PY.is_file():
            raise MoveAbort(f"keyence python missing: {KEYENCE_PY}")
        self._proc = subprocess.Popen(
            [str(KEYENCE_PY), "-c", _RTDE_CHILD, ROBOT_IP, "run" if control else "recv"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def call(self, cmd: dict):
        if self._proc.stdin is None or self._proc.stdout is None:
            raise MoveAbort("RTDE helper has no pipes")
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise MoveAbort("RTDE helper exited")
        return json.loads(line)

    def pose(self) -> np.ndarray:
        return np.asarray(self.call({"op": "pose"}), dtype=np.float64)

    def wrench(self) -> np.ndarray:
        raw = np.asarray(self.call({"op": "force"}), dtype=np.float64).reshape(-1)
        return raw[:3]

    def mean_wrench(self, seconds: float) -> np.ndarray:
        samples = []
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            samples.append(self.wrench())
            time.sleep(0.02)
        return np.mean(samples, axis=0)

    def speed(self) -> float:
        vel = np.asarray(self.call({"op": "speed"}), dtype=np.float64).reshape(-1)
        return float(np.linalg.norm(vel[:3]))

    def movel(self, pose: np.ndarray, speed: float) -> None:
        if not self.call({"op": "movel", "pose": np.asarray(pose, dtype=np.float64).tolist(), "speed": speed}):
            raise MoveAbort("moveL rejected")

    def stop(self) -> None:
        try:
            self.call({"op": "stopl"})
        except Exception:
            pass

    def close(self) -> None:
        try:
            self.call({"op": "quit"})
        except Exception:
            pass
        self._proc.kill()


def show(server, tcp, plans, field_path, T_base_from_fix, stream: bool) -> int:
    del plans, field_path, T_base_from_fix
    arm = _Arm(False) if stream else None
    print("Dry-run. This process does not move the arm. Ctrl-C closes it.", flush=True)
    if arm is None:
        print("No RTDE connection.", flush=True)
    samples = []
    started = time.perf_counter()
    reported = False
    try:
        while True:
            if arm is not None:
                pose = arm.pose()
                tcp.position = tuple(pose[:3].tolist())
                tcp.wxyz = tuple(rotvec_to_wxyz(pose[3:]).tolist())
                samples.append(arm.wrench())
                if not reported and time.perf_counter() - started >= 10.0:
                    arr = np.vstack(samples)
                    mag = np.linalg.norm(arr, axis=1)
                    print(
                        f"idle 10s pose m {pose[0]:+.4f} {pose[1]:+.4f} {pose[2]:+.4f}  "
                        f"n {len(arr)}",
                        flush=True,
                    )
                    print(
                        "idle 10s F std N "
                        + " ".join(f"{v:.3f}" for v in arr.std(axis=0))
                        + f"  |F| mean {mag.mean():.3f} std {mag.std():.3f}",
                        flush=True,
                    )
                    reported = True
            time.sleep(0.05)
    except KeyboardInterrupt:
        return 0
    finally:
        if arm is not None:
            arm.close()


class MoveAbort(RuntimeError):
    pass


def move_to(
    arm: _Arm,
    pose: np.ndarray,
    speed: float,
    baseline: np.ndarray,
    stop_n: float | None = None,
    axis: np.ndarray | None = None,
) -> str:
    if speed - 1e-9 > max(HOVER_SPEED, DESCEND_SPEED):
        raise MoveAbort(f"speed cap {speed} m/s")
    pose = np.asarray(pose, dtype=np.float64).reshape(6)
    now = arm.pose()
    if not in_box(now[:3]) or not in_box(pose[:3]):
        raise MoveAbort("TCP or target is outside the workspace box")
    arm.movel(pose, speed)
    deadline = time.time() + 180.0
    try:
        while time.time() < deadline:
            wrench = arm.wrench()
            delta = wrench - baseline
            if float(np.linalg.norm(delta)) > ABORT_N:
                arm.stop()
                raise MoveAbort(f"|ΔF| {np.linalg.norm(delta):.1f} N")
            if axis is not None and stop_n is not None and normal_delta(wrench, baseline, axis) > stop_n:
                arm.stop()
                return "force"
            speed_now = arm.speed()
            if speed_now > speed * 1.25 + 0.002:
                arm.stop()
                raise MoveAbort(f"speed {speed_now * 1e3:.1f} mm/s")
            cur = arm.pose()
            if np.linalg.norm(cur[:3] - pose[:3]) < 5e-4 and speed_now < 1e-3:
                arm.stop()
                return "arrived"
            time.sleep(0.02)
        arm.stop()
        raise MoveAbort("move timed out")
    except MoveAbort:
        arm.stop()
        raise


def fixture_xyz(point_base: np.ndarray, T_fixture_from_base: np.ndarray) -> np.ndarray:
    transform = np.asarray(T_fixture_from_base, dtype=np.float64)
    return transform[:3, :3] @ np.asarray(point_base, dtype=np.float64).reshape(3) + transform[:3, 3]


def run_touches(plans, vertices, normals, T_fixture_from_base, server, tcp, stop_n: float) -> int:
    if not all(plan["in_box"] for plan in plans):
        print("Refusing to move. A hover or a descent end is outside the workspace box.")
        return 1
    print("Right arm only. Ctrl-C during the pause aborts before the first move.", flush=True)
    for left in range(3, 0, -1):
        print(f"  {left}", flush=True)
        time.sleep(1.0)
    arm = _Arm(True)
    errors = []
    hover_pose = None
    try:
        for plan in plans:
            outward = _unit(plan["hover_base"] - plan["end_base"])
            parked = arm.wrench()
            move_to(arm, plan["hover_pose"], HOVER_SPEED, parked)
            hover_pose = plan["hover_pose"]
            baseline = arm.mean_wrench(TARE_S)
            print(
                f"point {plan['index']}  hover mean N "
                + " ".join(f"{v:+.2f}" for v in baseline),
                flush=True,
            )
            reason = move_to(
                arm, plan["end_pose"], DESCEND_SPEED, baseline, stop_n=stop_n, axis=outward,
            )
            pose = arm.pose()
            tcp.position = tuple(pose[:3].tolist())
            tcp.wxyz = tuple(rotvec_to_wxyz(pose[3:]).tolist())
            err = signed_mm(fixture_xyz(pose[:3], T_fixture_from_base), vertices, normals)
            along = normal_delta(arm.wrench(), baseline, outward)
            errors.append(err)
            mark_contact(server, plan["index"], pose[:3], err)
            print(
                f"point {plan['index']}  normal error {err:+.2f} mm  {reason}  |ΔF·n| {along:.2f} N",
                flush=True,
            )
            move_to(arm, hover_pose, HOVER_SPEED, baseline)
            hover_pose = None
    except MoveAbort as exc:
        print(f"ABORT {exc}", flush=True)
        if hover_pose is not None:
            try:
                move_to(arm, hover_pose, HOVER_SPEED, None)
            except Exception as retract_exc:
                print(f"retract failed: {retract_exc}", flush=True)
                arm.stop()
        return 1
    finally:
        arm.close()
    rms = float(np.sqrt(np.mean(np.square(errors))))
    print(f"RMS {rms:.2f} mm  over {len(errors)} points", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--arm", action="store_true", help="Stream the TCP. Dry-run still does not move.")
    parser.add_argument("--stop-n", type=float, default=STOP_N, help="Stop the descent when |ΔF·n| exceeds this.")
    parser.add_argument("--field", type=Path, default=FIELD, help="Mold field npz. Default is the v4 field.")
    parser.add_argument(
        "--extrinsics",
        type=Path,
        default=OCTOBER,
        help="Workcell extrinsics yaml. Default is the October file.",
    )
    return parser


def resolve_input(path: Path) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    alt = _REPO / path
    if alt.is_file():
        return alt
    raise FileNotFoundError(path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _self_check()
    try:
        field_path = resolve_input(args.field)
        extrinsics_path = resolve_input(args.extrinsics)
    except FileNotFoundError as exc:
        print(f"missing: {exc}", file=sys.stderr)
        return 1
    extrinsics = load_workcell_extrinsics(str(extrinsics_path))
    vertices, normals, frames = load_surface(field_path)
    plans = plan_touches(vertices, normals, frames, extrinsics.T_right_base_from_fixture)
    print(f"field: {field_path}")
    print(f"extrinsics: {extrinsics.path}")
    _print_plans(plans)
    try:
        server, tcp = open_viewer(plans, field_path, extrinsics.T_right_base_from_fixture)
        if args.dry_run:
            return show(server, tcp, plans, field_path, extrinsics.T_right_base_from_fixture, args.arm)
        return run_touches(
            plans, vertices, normals, extrinsics.T_fixture_from_right_base, server, tcp, args.stop_n,
        )
    except MoveAbort as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
