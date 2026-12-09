"""Seeded paper-run goldens. The noise draws use one generator per device.

Generate from the pre-merge checkout (``--write``). The test recomputes with
the checkout on PYTHONPATH and compares. Guards and caps are exact. Actions,
targets, and stiffness match within 1e-5. Does not connect to the robot.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np

SEED = 20261203
EXEC_H = 6
N_OBS = 20
HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"

TRAIN_FIELD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/"
    "stringer_v3.5_fixb_odom_corr/shared/fixb_field.npz"
)
BLUE_FIELD = (
    "/mnt/data/umidata/ft/held_out_mold/blue_stringer_20261124/"
    "field_pca_r020/fixb_field.npz"
)
V4_FIELD = (
    "/mnt/data/umidata/ft/mold_aware_datasets/stringer_v4_fixb/shared/fixb_field.npz"
)
R1REL_CKPT = "/mnt/data/umidata/ft/training_outputs/oct_v35_h4s_r1rel_local/latest_e200.ckpt"
BASE_CKPT = (
    "/mnt/data/umidata/ft/training_outputs/oct_v35_h4s_odom_r1rel/checkpoints/latest.ckpt"
)
V4_CKPT = "/mnt/data/umidata/ft/training_outputs/v4_field_smooth/latest.ckpt"

R1REL_ROOT = "/home/boeing/umi_ft_ws/worktrees/UMI-FT-r1rel_local"
V4_ROOT = "/home/boeing/umi_ft_ws/worktrees/UMI-FT-v4_launch_guard"
NODEPTH_ROOT = "/home/boeing/umi_ft_ws/worktrees/UMI-FT-v4_nodepth"
# Those checkouts are gone. The yamls live on surface_frame and are the same bytes.
_CFG = (
    "/home/boeing/umi_ft_ws/worktrees/UMI-FT-surface_frames/"
    "PyriteConfig/tasks/umift"
)
EYE = _CFG + "/layup_workcell_extrinsics_20261202_blue_eye.yaml"
OCTOBER = _CFG + "/layup_workcell_extrinsics.yaml"
ORANGE = _CFG + "/layup_workcell_extrinsics_20261116_orange.yaml"

CAPS = {
    "UMIFT_V4_FIELD": "1",
    "UMIFT_HIST_STIFFNESS": "1",
    "UMIFT_VT_MAX_DEPTH_MM": "10",
    "UMIFT_PRESS_FORCE_MAX_N": "40",
    "UMIFT_WRENCH_MAX_N": "90",
    "UMIFT_STIFFNESS_MAX": "3000",
    "UMIFT_TANGENTIAL_STIFFNESS": "3000",
}

CASES = {
    "r1rel_train": {
        "root": R1REL_ROOT,
        "log": "/home/boeing/data/control_log/r1rel_local_e195_trainmold/"
        "oct_v35_h4s_r1rel_local_e-1_rollout1_1796165845",
        "episode": "/home/boeing/umi_ft_ws/UMI-FT/runs/episode_1796165845",
        "ckpt": R1REL_CKPT,
        "env": {
            "UMIFT_R1REL_LOCAL": "1",
            "UMIFT_VT_CLAMP": "1",
            "UMIFT_MOLD_FIELD": TRAIN_FIELD,
            "UMIFT_WORKCELL_EXTRINSICS": OCTOBER,
        },
    },
    "r1rel_blue": {
        "root": R1REL_ROOT,
        "log": "/home/boeing/data/control_log/r1rel_local_e195_bluemold/"
        "oct_v35_h4s_r1rel_local_e-1_rollout0_1796254189",
        "episode": "/home/boeing/umi_ft_ws/UMI-FT/runs/episode_1796254189",
        "ckpt": R1REL_CKPT,
        "env": {
            "UMIFT_R1REL_LOCAL": "1",
            "UMIFT_VT_CLAMP": "1",
            "UMIFT_MOLD_FIELD": BLUE_FIELD,
            "UMIFT_WORKCELL_EXTRINSICS": EYE,
        },
    },
    "baseline_blue": {
        "root": R1REL_ROOT,
        "log": "/home/boeing/data/control_log/r1rel_e195_bluemold/"
        "checkpoints_e-1_rollout0_1796253320",
        "episode": "/home/boeing/umi_ft_ws/UMI-FT/runs/episode_1796253320",
        "ckpt": BASE_CKPT,
        "env": {
            "UMIFT_MOLD_FIELD": BLUE_FIELD,
            "UMIFT_WORKCELL_EXTRINSICS": EYE,
        },
    },
    "v4_caps": {
        "root": V4_ROOT,
        "log": "/home/boeing/data/control_log/v4_smooth_e185_trainmold/"
        "v4_field_smooth_e-1_rollout0_1796249013",
        "episode": "/home/boeing/umi_ft_ws/UMI-FT/runs/episode_1796249013",
        "ckpt": V4_CKPT,
        "env": {
            **CAPS,
            "UMIFT_V4_FIELD_NPZ": V4_FIELD,
            "UMIFT_WORKCELL_EXTRINSICS": ORANGE,
        },
    },
    "v4_nodepth": {
        "root": NODEPTH_ROOT,
        "log": "/home/boeing/data/control_log/v4_smooth_e185_trainmold/"
        "v4_field_smooth_e-1_rollout0_1796249013",
        "episode": "/home/boeing/umi_ft_ws/UMI-FT/runs/episode_1796249013",
        "ckpt": V4_CKPT,
        "env": {
            "UMIFT_V4_FIELD": "1",
            "UMIFT_HIST_STIFFNESS": "1",
            "UMIFT_FFSA_DEPTH": "0",
            "UMIFT_V4_FIELD_NPZ": V4_FIELD,
            "UMIFT_WORKCELL_EXTRINSICS": OCTOBER,
        },
        "zero_depth": True,
    },
}


def _scripts(root: Path) -> Path:
    return root / "surface"


def _need(root: Path, *names: str) -> bool:
    return all((_scripts(root) / name).is_file() for name in names)


def case_ready(name: str) -> bool:
    root = Path(os.environ.get("UMIFT_ROOT", ""))
    spec = CASES[name]
    if name.startswith("r1rel") or name == "baseline_blue":
        return _need(root, "mold_aware_runtime.py") and (
            name == "baseline_blue" or _need(root, "r1rel_local.py")
        )
    if name == "v4_caps":
        return _need(root, "v4_field_runtime.py", "mold_aware_runtime.py")
    if name == "v4_nodepth":
        return _need(root, "v4_field_runtime.py")
    return False


def _pick(n: int, k: int = N_OBS) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _robot(episode: Path):
    path = episode / "robot_data_0.json"
    if not path.is_file() or path.stat().st_size < 100:
        return None
    text = path.read_text(errors="replace")
    times = np.array(
        [float(x) for x in re.findall(r'"robot_time_stamps":\s*([0-9.eE+-]+)', text)],
        dtype=np.float64,
    ) / 1000.0
    poses = np.array(
        [np.fromstring(item, sep=",")[:7] for item in re.findall(r'"ts_pose_fb":\s*\[([^\]]+)\]', text)],
        dtype=np.float64,
    )
    if len(poses) == 0 or len(poses) != len(times):
        return None
    return times, poses


def _packer_prefix(robot, pose, stamp, rgb):
    """Poses the live ring already held. The episode file starts at the first sample.

    The packer stays unready until a sample is older than the last one by the
    lookahead, so a short prefix is held back across the image window.
    """
    rgb = np.asarray(rgb, dtype=np.float64).reshape(-1)
    start = float(rgb[0]) if len(rgb) else float(stamp) - 8.0
    times = poses = None
    if robot is not None:
        times, poses = robot
        take = np.flatnonzero(times <= float(stamp) + 0.05)
        if len(take) > 500:
            take = take[:: max(1, len(take) // 500)]
        if len(take):
            times, poses = times[take], poses[take]
        else:
            times, poses = None, None
    if times is None or float(times[-1] - times[0]) < 0.2:
        stop = float(times[0]) if times is not None else float(stamp)
        grid = np.arange(start, stop, 0.02)
        held = poses[:1] if poses is not None else pose.reshape(1, 7)
        if len(grid) == 0:
            grid = np.array([start, float(stamp)], dtype=np.float64)
        prefix = np.repeat(held, len(grid), axis=0)
        if times is None:
            return grid, prefix
        return np.concatenate([grid, times]), np.concatenate([prefix, poses])
    return times, poses


def _predict(policy, batched, seed: int):
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gens = {}
    original = torch.randn

    def _randn(*args, **kwargs):
        if kwargs.get("generator") is None:
            device = kwargs.get("device", None)
            dev = torch.device(device) if device is not None else torch.device("cpu")
            key = str(dev)
            if key not in gens:
                gens[key] = torch.Generator(device=dev)
                gens[key].manual_seed(seed)
            kwargs["generator"] = gens[key]
        return original(*args, **kwargs)

    torch.randn = _randn
    try:
        with torch.no_grad():
            action = policy.predict_action(batched)["sparse"][0].detach().cpu().numpy()
    finally:
        torch.randn = original
    return np.asarray(action, dtype=np.float64)


def _obs(group, index: int, zero_depth: bool):
    import torch

    obs = group[f"horizon_{index}"]["obs_policy"]
    arrays = {}
    for key in obs.keys():
        value = np.asarray(obs[key], dtype=np.float32)
        if zero_depth and key == "depth_0":
            value = np.zeros_like(value)
        arrays[key] = torch.as_tensor(value).unsqueeze(0)
    pose = np.asarray(
        group[f"horizon_{index}"]["obs_inference"]["ts_pose_fb_0"], dtype=np.float64
    ).reshape(7)
    stamp = float(np.asarray(group[f"horizon_{index}"]["action"]["timestamps_s"]).reshape(-1)[0])
    rgb = np.asarray(
        group[f"horizon_{index}"]["obs_inference"]["rgb_time_stamps_0"], dtype=np.float64
    ).reshape(-1)
    wrench = np.asarray(group[f"horizon_{index}"]["action"]["wrench"], dtype=np.float64).reshape(-1)
    return {"sparse": arrays}, pose, stamp, rgb, wrench


def _post(action, pose, robot, stamp, rgb):
    import PyriteUtility.spatial_math.spatial_utilities as su
    from PyriteConfig.tasks.umift.umift_type_conversions import action21_postprocess

    if os.environ.get("UMIFT_R1REL_LOCAL") == "1":
        from surface.backends.hardware.r1rel_local import ingest_base_poses, reset_online_carry, set_packer_query_time

        reset_online_carry()
        held_t, held_p = _packer_prefix(robot, pose, stamp, rgb)
        ingest_base_poses(held_p, held_t, rgb)
        set_packer_query_time(float(stamp))
    elif os.environ.get("UMIFT_V4_FIELD") == "1":
        from surface.backends.hardware.v4_field_runtime import ingest_base_poses, reset_online_carry, set_packer_query_time

        reset_online_carry()
        held_t, held_p = _packer_prefix(robot, pose, stamp, rgb)
        ingest_base_poses(held_p, held_t, rgb)
        set_packer_query_time(float(stamp))
    se3 = su.pose7_to_SE3(pose.reshape(1, 7))[0]
    absolute, virtual, stiffness, _eoat = action21_postprocess(action, [se3], [0])
    n = min(EXEC_H, int(absolute[0].shape[0]))
    nominal = su.SE3_to_pose7(absolute[0][:n])
    vt = su.SE3_to_pose7(virtual[0][:n])
    raw_k = np.asarray(stiffness[0], dtype=np.float64).reshape(-1)[:n]
    return nominal, vt, raw_k, n


def _stiffness(nominal, vt, raw_k, pose):
    from surface.backends.hardware.mold_aware_runtime import compliance_command, hist_stiffness_enabled, rebuild_hist_stiffness
    import PyriteUtility.spatial_math.spatial_utilities as su

    nominal_se3 = su.pose7_to_SE3(nominal)
    vt_se3 = su.pose7_to_SE3(vt)
    _nom, _vt, mats, _raw, floored = compliance_command(nominal_se3, vt_se3, raw_k, pose)
    if hist_stiffness_enabled():
        mats = rebuild_hist_stiffness(nominal, vt, floored)
    return np.asarray(mats, dtype=np.float64), np.asarray(floored, dtype=np.float64)


def _clamp(nominal, vt, stiffness, pose):
    fired = np.zeros(len(vt), dtype=np.int64)
    if os.environ.get("UMIFT_VT_CLAMP", "").strip() != "1":
        return nominal, vt, stiffness, fired
    from surface.field.fixb_field import FixBMoldField
    from surface.backends.hardware.mold_aware_runtime import clamp_command_xyz, stiffness_after_vt_clamp
    from PyriteConfig.tasks.umift.workcell_frames import load_workcell_extrinsics

    class _Runtime:
        def __init__(self, field):
            self.field = field

        def _outward_normal(self, rotation):
            normal = np.asarray(rotation, dtype=np.float64)[..., 2]
            if getattr(self.field, "orientation_z_inward", False):
                return -normal
            return normal

    field = FixBMoldField(os.environ["UMIFT_MOLD_FIELD"])
    T = np.asarray(load_workcell_extrinsics().T_fixture_from_right_base)
    nom_xyz, vt_xyz, report = clamp_command_xyz(
        _Runtime(field), nominal[:, :3], vt[:, :3], T, pose
    )
    nominal = np.array(nominal, copy=True)
    vt = np.array(vt, copy=True)
    nominal[:, :3] = nom_xyz
    vt[:, :3] = vt_xyz
    fired = np.asarray(report["vt_clamp_fired"], dtype=np.int64)
    if np.any(fired):
        stiffness = stiffness_after_vt_clamp(nominal, vt, _press_axis(stiffness), pose)
    return nominal, vt, np.asarray(stiffness, dtype=np.float64), fired


def _press_axis(stiffness):
    mats = np.asarray(stiffness, dtype=np.float64).reshape(6, -1)
    n = mats.shape[1] // 6
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        block = mats[:3, 6 * i : 6 * i + 3]
        out[i] = np.linalg.eigvalsh(block)[0]
    return out


def _caps(vt, nominal, stiffness, raw_k, pose, wrench):
    vt_fired = np.int64(0)
    press_fired = np.int64(0)
    guard = np.int64(0)
    wrench_over = np.int64(0)
    if os.environ.get("UMIFT_V4_FIELD", "").strip() != "1":
        return vt, stiffness, vt_fired, press_fired, guard, wrench_over
    from surface.backends.hardware.v4_field_runtime import DECODE_FIELD_MAX_DEG, field_normal_angle

    tcp = np.asarray(pose, dtype=np.float64).reshape(-1)[:3]
    angle = float(field_normal_angle(tcp))
    guard = np.int64(angle > float(DECODE_FIELD_MAX_DEG))
    depth = os.environ.get("UMIFT_VT_MAX_DEPTH_MM", "").strip()
    if depth:
        from surface.backends.hardware.v4_field_runtime import cap_virtual_target_depth

        vt, n_fired, _raw = cap_virtual_target_depth(vt, tcp, float(depth) / 1000.0)
        vt_fired = np.int64(n_fired)
    press = os.environ.get("UMIFT_PRESS_FORCE_MAX_N", "").strip()
    if press:
        from surface.backends.hardware.mold_aware_runtime import clip_press_stiffness, hist_stiffness_enabled, rebuild_hist_stiffness
        from surface.backends.hardware.v4_field_runtime import cap_press_force

        limited = clip_press_stiffness(raw_k)
        vt, n_fired, _raw = cap_press_force(vt, tcp, limited, float(press))
        press_fired = np.int64(n_fired)
        if n_fired and hist_stiffness_enabled():
            stiffness = rebuild_hist_stiffness(nominal, vt, limited[: len(vt)])
    wrench_cap = os.environ.get("UMIFT_WRENCH_MAX_N", "").strip()
    if wrench_cap and np.linalg.norm(wrench[:3]) >= float(wrench_cap):
        wrench_over = np.int64(1)
    return vt, np.asarray(stiffness, dtype=np.float64), vt_fired, press_fired, guard, wrench_over


def evaluate(name: str) -> dict:
    import torch
    import zarr
    from PyriteUtility.pytorch_utils.model_io import load_policy

    spec = CASES[name]
    os.environ.update(spec["env"])
    for key in (
        "UMIFT_R1REL_LOCAL",
        "UMIFT_VT_CLAMP",
        "UMIFT_V4_FIELD",
        "UMIFT_HIST_STIFFNESS",
        "UMIFT_FFSA_DEPTH",
        "UMIFT_VT_MAX_DEPTH_MM",
        "UMIFT_PRESS_FORCE_MAX_N",
        "UMIFT_WRENCH_MAX_N",
        "UMIFT_STIFFNESS_MAX",
        "UMIFT_TANGENTIAL_STIFFNESS",
    ):
        if key not in spec["env"]:
            os.environ.pop(key, None)
    if spec["env"].get("UMIFT_R1REL_LOCAL") == "1":
        from surface.backends.hardware.r1rel_local import install_postprocess

        install_postprocess()
    if spec["env"].get("UMIFT_V4_FIELD") == "1":
        from surface.backends.hardware.v4_field_runtime import install_postprocess

        install_postprocess()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, _shape = load_policy(spec["ckpt"], device)
    policy.eval()
    group = zarr.open(spec["log"], mode="r")
    indexes = _pick(sum(1 for key in group.keys() if str(key).startswith("horizon_")))
    limit = int(os.environ.get("GOLDEN_MAX", "0") or "0")
    if limit:
        indexes = indexes[:limit]
    robot = _robot(Path(spec["episode"]))
    zero_depth = bool(spec.get("zero_depth"))
    rows = []
    for index in indexes:
        batched, pose, stamp, rgb, wrench = _obs(group, index, zero_depth)
        batched["sparse"] = {
            key: value.to(device) for key, value in batched["sparse"].items()
        }
        action = _predict(policy, batched, SEED + int(index))
        nominal, vt, raw_k, n = _post(action, pose, robot, stamp, rgb)
        stiffness, _floored = _stiffness(nominal, vt, raw_k, pose)
        nominal, vt, stiffness, clamp_fired = _clamp(nominal, vt, stiffness, pose)
        vt, stiffness, vt_fired, press_fired, guard, wrench_over = _caps(
            vt, nominal, stiffness, raw_k, pose, wrench
        )
        rows.append(
            {
                "index": index,
                "action": action,
                "nominal": nominal,
                "vt": vt,
                "stiffness": stiffness,
                "clamp_fired": clamp_fired,
                "vt_fired": int(vt_fired),
                "press_fired": int(press_fired),
                "guard": int(guard),
                "wrench_over": int(wrench_over),
                "n": n,
            }
        )
    width = max(row["n"] for row in rows)
    return {
        "horizon": np.array([row["index"] for row in rows], dtype=np.int64),
        "action21": np.stack([row["action"] for row in rows]),
        "nominal": _pad_rows(rows, "nominal", (width, 7)),
        "virtual": _pad_rows(rows, "vt", (width, 7)),
        "stiffness": _pad_rows(rows, "stiffness", (6, 6 * width)),
        "clamp_fired": _pad_rows(rows, "clamp_fired", (width,), dtype=np.int64),
        "vt_cap_fired": np.array([row["vt_fired"] for row in rows], dtype=np.int64),
        "press_cap_fired": np.array([row["press_fired"] for row in rows], dtype=np.int64),
        "guard_over": np.array([row["guard"] for row in rows], dtype=np.int64),
        "wrench_over": np.array([row["wrench_over"] for row in rows], dtype=np.int64),
    }


def _fit(value, shape):
    out = np.zeros(shape, dtype=np.float64)
    src = np.asarray(value)
    slices = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, shape))
    out[slices] = src[slices]
    return out


def _pad_rows(rows, key, shape, dtype=np.float64):
    out = np.zeros((len(rows),) + shape, dtype=dtype)
    for i, row in enumerate(rows):
        out[i] = _fit(row[key], shape)
    return out


def _save(name: str, payload: dict) -> Path:
    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / f"{name}.npz"
    np.savez_compressed(path, **payload)
    return path


def compare(name: str, payload: dict) -> None:
    ref = np.load(GOLDEN / f"{name}.npz")
    for key in ("action21", "nominal", "virtual", "stiffness"):
        if payload[key].shape != ref[key].shape:
            raise AssertionError(f"{name} {key} shape {payload[key].shape} != {ref[key].shape}")
        err = float(np.max(np.abs(payload[key] - ref[key])))
        if err > 1e-5:
            raise AssertionError(f"{name} {key} max abs err {err}")
    for key in ("clamp_fired", "vt_cap_fired", "press_cap_fired", "guard_over", "wrench_over", "horizon"):
        if not np.array_equal(payload[key], ref[key]):
            raise AssertionError(f"{name} {key} changed")


def _child_env(root: str) -> dict:
    env = os.environ.copy()
    env["UMIFT_ROOT"] = root
    env["PYTHONPATH"] = ":".join(
        [
            f"{root}/PyriteML",
            f"{root}/PyriteML/multimodal_representation/multimodal",
            f"{root}/PyriteUtility",
            root,
            f"{root}/surface",
            "/home/boeing/umi_ft_ws",
        ]
    )
    env.setdefault("PYRITE_CHECKPOINT_FOLDERS", "/mnt/data/umidata/ft/training_outputs")
    env.setdefault(
        "PYRITE_HARDWARE_CONFIG_FOLDERS",
        "/home/boeing/umi_ft_ws/hardware_interfaces/workcell/table_top_manip/config",
    )
    return env


def write_all() -> None:
    import subprocess

    py = sys.executable
    for name, spec in CASES.items():
        print(f"[golden] write {name} from {spec['root']}", flush=True)
        proc = subprocess.run(
            [py, str(Path(__file__).resolve()), "--one", name],
            env=_child_env(spec["root"]),
            check=False,
            text=True,
        )
        if proc.returncode != 0:
            raise SystemExit(f"golden write failed for {name}")


if __name__ == "__main__":
    sys.path.insert(0, str(_scripts(Path(os.environ["UMIFT_ROOT"]))))
    if "--one" in sys.argv:
        name = sys.argv[sys.argv.index("--one") + 1]
        path = _save(name, evaluate(name))
        print(f"[golden] {name} -> {path} ({path.stat().st_size} bytes)", flush=True)
    elif "--write" in sys.argv:
        write_all()
    else:
        raise SystemExit("usage: golden_paper.py --write | --one NAME")
