from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np
from gymnasium.spaces.utils import flatdim

from tactex.typing import Ray2D

type ContinuousAction = np.ndarray[tuple[int, 2], np.dtype[np.float32]]
type DiscreteAction = np.ndarray[tuple[int, 2], np.dtype[np.int32]]
type Action = ContinuousAction | DiscreteAction


class ActionMapper[TAction: Action](ABC):
    @property
    @abstractmethod
    def space(self) -> gym.Space: ...

    @abstractmethod
    def to_rays(self, action: TAction) -> Ray2D: ...

    @abstractmethod
    def from_angles(self, start: np.ndarray, end: np.ndarray) -> TAction: ...

    @property
    def dim(self) -> int:
        return flatdim(self.space)


class AbsoluteAngleActionMapper(ActionMapper[ContinuousAction]):
    def __init__(self, resolution: int):
        self.resolution: int = resolution

    @property
    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def to_rays(self, action: ContinuousAction) -> Ray2D:
        angles: np.ndarray = (action + 1.0) * np.pi
        radius: float = float(self.resolution / 2 * np.sqrt(2))
        center: np.ndarray = np.array([self.resolution / 2, self.resolution / 2])
        start: np.ndarray = (
            np.stack(
                [
                    radius * np.cos(angles[..., 0]),
                    radius * np.sin(angles[..., 0]),
                ],
                axis=-1,
            )
            + center
        )
        end: np.ndarray = (
            np.stack(
                [
                    radius * np.cos(angles[..., 1]),
                    radius * np.sin(angles[..., 1]),
                ],
                axis=-1,
            )
            + center
        )
        rays: Ray2D = np.stack([start, end], axis=-2)
        return rays[:, None, ...]

    def from_angles(self, angles: np.ndarray) -> ContinuousAction:
        v0: np.ndarray = (angles[:, 0] % (2 * np.pi)) / np.pi - 1.0
        v1: np.ndarray = (angles[:, 1] % (2 * np.pi)) / np.pi - 1.0
        return np.stack([v0, v1], axis=-1).astype(np.float32)


class RelativeAngleActionMapper(ActionMapper[ContinuousAction]):
    def __init__(self, resolution: int):
        self.resolution: int = resolution

    @property
    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def to_rays(self, action: ContinuousAction) -> Ray2D:
        angles: np.ndarray = (action + 1.0) * np.pi
        radius: float = float(self.resolution / 2 * np.sqrt(2))
        center: np.ndarray = np.array([self.resolution / 2, self.resolution / 2])
        start: np.ndarray = (
            np.stack(
                [
                    radius * np.cos(angles[..., 0]),
                    radius * np.sin(angles[..., 0]),
                ],
                axis=-1,
            )
            + center
        )
        end: np.ndarray = (
            np.stack(
                [
                    radius * np.cos(angles[..., 0] + angles[..., 1]),
                    radius * np.sin(angles[..., 0] + angles[..., 1]),
                ],
                axis=-1,
            )
            + center
        )
        rays: Ray2D = np.stack([start, end], axis=-2)
        return rays[:, None, ...]

    def from_angles(self, angles: np.ndarray) -> ContinuousAction:
        v0: np.ndarray = (angles[:, 0] % (2 * np.pi)) / np.pi - 1.0
        v1: np.ndarray = ((angles[:, 1] - angles[:, 0]) % (2 * np.pi)) / np.pi - 1.0
        return np.stack([v0, v1], axis=-1).astype(np.float32)


class DirectionVectorActionMapper(ActionMapper[ContinuousAction]):
    def __init__(self, resolution: int):
        self.resolution = resolution

    @property
    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def to_rays(self, action: ContinuousAction) -> Ray2D:
        theta_start: np.ndarray = np.arctan2(action[..., 1], action[..., 0])
        theta_end: np.ndarray = np.arctan2(action[..., 3], action[..., 2])

        radius: float = float(self.resolution / 2 * np.sqrt(2))
        center: np.ndarray = np.array([self.resolution / 2, self.resolution / 2])

        start = (
            np.stack(
                [radius * np.cos(theta_start), radius * np.sin(theta_start)], axis=-1
            )
            + center
        )
        end = (
            np.stack([radius * np.cos(theta_end), radius * np.sin(theta_end)], axis=-1)
            + center
        )
        return np.stack([start, end], axis=-2)[:, None, ...]

    def from_angles(self, angles: np.ndarray) -> ContinuousAction:
        return np.stack(
            [
                np.cos(angles[:, 0]),
                np.sin(angles[:, 0]),
                np.cos(angles[:, 1]),
                np.sin(angles[:, 1]),
            ],
            axis=-1,
        ).astype(np.float32)
