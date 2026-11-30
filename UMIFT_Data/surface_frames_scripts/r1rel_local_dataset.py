"""r1rel dataset whose positions are in the rate-limited field frame.

Subclasses the filtered r1rel dataset and replaces only the sample conversion.
The validation split builds a new sampler; this class arms that sampler too.
"""

from __future__ import annotations

import numpy as np
import zarr

from fixb_r1rel_dataset import UmiFTDatasetR1RelFiltered
from r1rel_local_convert import (
    action_local,
    obs_local,
    reset_query_carry,
    robot_index_at_rgb,
    set_query_carry,
)


def _arm(sampler) -> None:
    sampler.obs_to_obs_sample = obs_local
    sampler.action_to_action_sample = action_local


class UmiFTDatasetR1RelLocal(UmiFTDatasetR1RelFiltered):
    """October r1rel, positions in ``mold_R_follow_0`` at the query robot index."""

    def __init__(self, shape_meta: dict, dataset_path: str, **kwargs):
        super().__init__(shape_meta=shape_meta, dataset_path=dataset_path, **kwargs)
        root = zarr.open(dataset_path, "r")
        self._carry = {}
        for key in root["data"].keys():
            epi = int(key.split("_")[-1])
            self._carry[epi] = np.asarray(root["data"][key]["mold_R_follow_0"], dtype=np.float64).reshape(-1, 3, 3)
        _arm(self.sampler)

    def _R_at(self, epi_id: int, rgb_id: int) -> np.ndarray:
        epi = f"episode_{int(epi_id)}"
        obs = self.replay_buffer["data"][epi]["obs"]
        index = robot_index_at_rgb(obs["rgb_time_stamps_0"], obs["robot_time_stamps_0"], int(rgb_id))
        frames = self._carry[int(epi_id)]
        if index < 0 or index >= len(frames):
            raise IndexError(f"{epi} robot index {index} outside mold_R_follow_0 {len(frames)}")
        return frames[index]

    def __getitem__(self, idx: int):
        epi_id, rgb_id = self.sampler.indices[idx]
        token = set_query_carry(self._R_at(int(epi_id), int(rgb_id)))
        try:
            return super().__getitem__(idx)
        finally:
            reset_query_carry(token)

    def get_validation_dataset(self):
        val_set = super().get_validation_dataset()
        val_set._carry = self._carry
        _arm(val_set.sampler)
        return val_set
