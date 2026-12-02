from abc import ABC, abstractmethod

import numpy as np

from tactex.rl.state import TactexState

type Reward = np.ndarray[tuple[int], np.dtype[np.float32]]


class RewardFunction(ABC):
    @abstractmethod
    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        pass

    def __call__(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        return self.compute(prev_state, next_state)


class MSEReward(RewardFunction):
    def __init__(self, empty_ray_penalty: float = 0.01):
        self.empty_ray_penalty = empty_ray_penalty

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        gt = next_state.occupancy_grids.astype(np.float32)
        prev_pred = prev_state.predictions[:, 0].astype(np.float32)
        next_pred = next_state.predictions[:, 0].astype(np.float32)
        prev_mse = np.mean((prev_pred - gt) ** 2, axis=(1, 2))
        next_mse = np.mean((next_pred - gt) ** 2, axis=(1, 2))
        reward = prev_mse - next_mse

        newly_observed = (
            prev_state.traversal_grids[:, 2] & ~next_state.traversal_grids[:, 2]
        ).any(axis=(1, 2))
        reward = np.where(newly_observed, reward, reward - self.empty_ray_penalty)
        return reward.astype(np.float32)
