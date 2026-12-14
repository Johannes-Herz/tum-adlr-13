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


class RepeatRayPenalty(RewardFunction):
    def __init__(self, tolerance_deg: float):
        self.tolerance_deg = tolerance_deg

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        angles = next_state.ray_angles_deg[:, : next_state.step, :]
        delta = angles[:, -1:] - angles[:, :-1]
        distance = np.abs((delta + 180) % 360 - 180)
        repeats = (distance <= self.tolerance_deg).all(axis=-1)
        return -(repeats.sum(axis=1)).astype(np.float32)


class NearContactPenalty(RewardFunction):
    def __init__(self, threshold: float):
        self.threshold = threshold

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        contacts = next_state.ray_contact_points[:, : next_state.step, :]
        valid = contacts[:, :, 0] >= 0
        distance = np.linalg.norm(contacts[:, -1:] - contacts[:, :-1], axis=-1)
        near = valid[:, -1:] & valid[:, :-1] & (distance <= self.threshold)
        return -(near.sum(axis=1)).astype(np.float32)


class MSERewardFunction(RewardFunction):
    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        gt: np.ndarray = next_state.occupancy_grids.astype(np.float32)
        prev_pred: np.ndarray = prev_state.predictions[:, 0].astype(np.float32)
        next_pred: np.ndarray = next_state.predictions[:, 0].astype(np.float32)
        prev_mse: np.ndarray = np.mean((prev_pred - gt) ** 2, axis=(1, 2))
        next_mse: np.ndarray = np.mean((next_pred - gt) ** 2, axis=(1, 2))
        return (prev_mse - next_mse).astype(np.float32)


class IoURewardFunction(RewardFunction):
    def __init__(
        self,
        soft: bool = True,
        threshold: float = 0.5,
        eps: float = 1e-6,
    ):
        self.soft: bool = soft
        self.threshold: float = threshold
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
        return (next_iou - prev_iou).astype(np.float32)


class StepRewardFunction(RewardFunction):
    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        return np.full((prev_state.batch_size,), -1.0, dtype=np.float32)


class EmptyRayPenalty(RewardFunction):
    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        newly_observed = (
            prev_state.traversal_grids[:, 2] & ~next_state.traversal_grids[:, 2]
        ).any(axis=(1, 2))
        return -(~newly_observed).astype(np.float32)


class WeightedSumRewardFunction(RewardFunction):
    """Weighted sum of multiple reward functions."""

    def __init__(self, terms: list[tuple[RewardFunction, float]]):
        self.terms: list[tuple[RewardFunction, float]] = terms

    def compute(self, prev_state: TactexState, next_state: TactexState) -> Reward:
        total_reward = np.zeros((prev_state.batch_size,), dtype=np.float32)
        for term, weight in self.terms:
            total_reward += weight * term(prev_state, next_state)
        return total_reward
