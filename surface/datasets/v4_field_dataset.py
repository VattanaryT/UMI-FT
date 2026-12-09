"""His UmiFT dataset, with reference and virtual-target positions in the follow frame.

The source zarr is read as stored. Stiffness, rotation, gripper, and grasp force
stay on the stock TCP-relative path. The follow rotation is the sealed packer
array for that episode, indexed at the same robot sample the sampler uses.
"""

from __future__ import annotations

import numpy as np
import zarr

from PyriteConfig.tasks.umift.umift_type_conversions import action21_to_action_sample

from diffusion_policy.dataset.umift_dataset import UmiFTDataset

_CARRY = None


def _carry_var():
    global _CARRY
    if _CARRY is None:
        import contextvars

        _CARRY = contextvars.ContextVar("v4_field_R", default=None)
    return _CARRY


def robot_index_at_rgb(rgb_times, robot_times, rgb_id: int) -> int:
    query_time = np.squeeze(rgb_times)[int(rgb_id)]
    return int(np.searchsorted(np.squeeze(robot_times), query_time))


def local_action(action_sparse, id_list, base_pose, R_carry):
    """Stock action21, then reference and virtual-target xyz in ``R_carry``."""
    if len(id_list) != 1:
        raise RuntimeError("v4 field frame is one arm")
    stock = action21_to_action_sample(action_sparse, [], id_list, base_pose)
    R_now = np.asarray(base_pose[0][:3, :3])
    if np.array_equal(np.ascontiguousarray(R_carry), np.ascontiguousarray(R_now)):
        return stock
    sparse = np.array(stock["sparse"], copy=True)
    p_now = np.asarray(base_pose[0][:3, 3], dtype=np.float64)
    R = np.asarray(R_carry, dtype=np.float64).reshape(3, 3)
    for col in (0, 9):
        p = np.asarray(action_sparse[:, col : col + 3], dtype=np.float64)
        delta = (R.T @ (p - p_now).T).T
        sparse[:, col : col + 3] = delta.astype(sparse.dtype, copy=False)
    return {"sparse": sparse, "dense": stock["dense"]}


def action_field(action_sparse, action_dense, id_list, base_pose):
    R = _carry_var().get()
    if R is None:
        return action21_to_action_sample(action_sparse, action_dense, id_list, base_pose)
    return local_action(action_sparse, id_list, base_pose, R)


class UmiFTDatasetV4Field(UmiFTDataset):
    """``follow_path`` is an npz of ``episode_N`` arrays, shape ``(N_robot, 3, 3)``."""

    def __init__(self, shape_meta: dict, dataset_path: str, follow_path: str, **kwargs):
        super().__init__(shape_meta=shape_meta, dataset_path=dataset_path, **kwargs)
        root = zarr.open(follow_path, "r") if str(follow_path).endswith(".zarr") else None
        if root is not None:
            self._follow = {int(k.split("_")[-1]): np.asarray(root[k]) for k in root}
        else:
            packed = np.load(follow_path)
            self._follow = {int(k.split("_")[-1]): packed[k] for k in packed.files}
        self.sampler.action_to_action_sample = action_field

    def _R_at(self, epi_id: int, rgb_id: int) -> np.ndarray:
        epi = f"episode_{int(epi_id)}"
        obs = self.replay_buffer["data"][epi]["obs"]
        index = robot_index_at_rgb(obs["rgb_time_stamps_0"], obs["robot_time_stamps_0"], int(rgb_id))
        frames = self._follow[int(epi_id)]
        if index < 0 or index >= len(frames):
            raise IndexError(f"{epi} robot index {index} outside follow frames {len(frames)}")
        return frames[index]

    def __getitem__(self, idx: int):
        epi_id, rgb_id = self.sampler.indices[idx]
        token = _carry_var().set(self._R_at(int(epi_id), int(rgb_id)))
        try:
            return super().__getitem__(idx)
        finally:
            _carry_var().reset(token)

    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        val_set._follow = self._follow
        val_set.sampler.action_to_action_sample = action_field
        return val_set
