from abc import ABC, abstractmethod

import numpy as np

from tactex.rl.state import TactexState

type Reward = np.ndarray[tuple[int], np.dtype[np.float32]]


class RewardFunction(ABC):
    requires_ray_history = False

    @abstractmethod
    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        pass

    def __call__(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        return self.compute(prev_state, next_state)


class RepeatRayPenalty(RewardFunction):
    """
    Penalty for repeating rays that are too close to previous rays, defined via tolerance in degrees.
    Penalty is given per ray that is repeated, and is applied to the reward computed by the base reward function.
    """

    requires_ray_history = True

    def __init__(self, base: RewardFunction, penalty: float, tolerance_deg: float):
        self.base = base
        self.penalty = penalty
        self.tolerance_deg = tolerance_deg

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        reward = self.base(prev_state, next_state)
        angles = next_state.ray_angles_deg
        assert angles is not None
        delta = angles[:, -1:] - angles[:, :-1]
        distance = np.abs((delta + 180) % 360 - 180)
        # Allow for float32 rounding when mapping actions to rays.
        repeats = (distance <= self.tolerance_deg + 1e-4).all(axis=-1)
        reward -= self.penalty * repeats.sum(axis=1)
        return reward


class MSEReward(RewardFunction):
    def __init__(self, empty_ray_penalty: float = 0.01):
        self.empty_ray_penalty: float = empty_ray_penalty

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        gt: np.ndarray = next_state.occupancy_grids.astype(np.float32)
        prev_pred: np.ndarray = prev_state.predictions[:, 0].astype(np.float32)
        next_pred: np.ndarray = next_state.predictions[:, 0].astype(np.float32)
        prev_mse: np.ndarray = np.mean((prev_pred - gt) ** 2, axis=(1, 2))
        next_mse: np.ndarray = np.mean((next_pred - gt) ** 2, axis=(1, 2))
        reward: np.ndarray = prev_mse - next_mse

        newly_observed = (
            prev_state.traversal_grids[:, 2] & ~next_state.traversal_grids[:, 2]
        ).any(axis=(1, 2))
        reward = np.where(newly_observed, reward, reward - self.empty_ray_penalty)
        return reward.astype(np.float32)


class IoUReward(RewardFunction):
    def __init__(
        self,
        soft: bool = True,
        threshold: float = 0.5,
        empty_ray_penalty: float = 0.01,
        eps: float = 1e-6,
    ):
        self.soft: bool = soft
        self.threshold: float = threshold
        self.empty_ray_penalty: float = empty_ray_penalty
        self.eps: float = eps

    def iou(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        if not self.soft:
            pred = (pred > self.threshold).astype(np.float32)
        intersection: np.ndarray = (pred * gt).sum(axis=(1, 2))
        union: np.ndarray = (pred + gt - pred * gt).sum(axis=(1, 2))
        return (intersection + self.eps) / (union + self.eps)

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        gt: np.ndarray = next_state.occupancy_grids.astype(np.float32)
        prev_iou: np.ndarray = self.iou(
            prev_state.predictions[:, 0].astype(np.float32), gt
        )
        next_iou: np.ndarray = self.iou(
            next_state.predictions[:, 0].astype(np.float32), gt
        )
        reward: Reward = next_iou - prev_iou

        newly_observed = (
            prev_state.traversal_grids[:, 2] & ~next_state.traversal_grids[:, 2]
        ).any(axis=(1, 2))
        reward = np.where(newly_observed, reward, reward - self.empty_ray_penalty)
        return reward.astype(np.float32)


class StepReward(RewardFunction):
    def __init__(self, step_penalty: float = 0.01):
        self.step_penalty: float = step_penalty

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        reward: Reward = np.full(
            (prev_state.batch_size,), -self.step_penalty, dtype=np.float32
        )
        return reward
