from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np
import torch

from tactex.rl.actions import Action, ActionMapper
from tactex.rl.observation import Observation


class TactexPolicy(ABC):
    def __init__(self, action_mapper: ActionMapper):
        self.action_mapper: ActionMapper = action_mapper
        self.action_space: gym.Space = action_mapper.space

    @abstractmethod
    def act(self, observation: Observation, deterministic: bool = True) -> Action: ...

    @abstractmethod
    def reset(self) -> None: ...

    def __call__(self, observation: Observation) -> Action:
        return self.act(observation)

    def predict(
        self, observation: Observation, deterministic: bool = True
    ) -> tuple[Action, None]:
        """SB3-compatible interface so baselines work with the same eval loop."""
        return self.act(observation=observation, deterministic=deterministic), None


class RandomPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper):
        super().__init__(action_mapper)

    def act(self, observation: Observation, deterministic: bool = True) -> Action:
        B = observation["traversal_grids"].shape[0]
        return np.stack([self.action_space.sample() for _ in range(B)], axis=0)

    def reset(self) -> None:
        pass


class RadialPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper, max_steps: int):
        super().__init__(action_mapper)
        self.max_steps = max_steps
        self.start_angles: np.ndarray = self._sweep()
        self.step: int = 0

    @abstractmethod
    def _sweep(self) -> np.ndarray: ...

    def _shuffle(self) -> None:
        np.random.shuffle(self.start_angles)

    def act(self, observation: Observation, deterministic: bool = True) -> Action:
        if not deterministic and self.step == 0:
            self._shuffle()

        B: int = observation["traversal_grids"].shape[0]
        start_angle: float = float(self.start_angles[self.step % self.max_steps])
        end_angle: float = float((start_angle + np.pi) % (2 * np.pi))
        self.step += 1
        angles: np.ndarray = np.tile(
            np.array([start_angle, end_angle], dtype=np.float32), (B, 1)
        )
        return self.action_mapper.from_angles(angles=angles)

    def reset(self) -> None:
        self.step = 0
        self.start_angles = self._sweep()


class RandomRadialPolicy(RadialPolicy):
    def _sweep(self) -> np.ndarray:
        return np.random.uniform(0, 2 * np.pi, self.max_steps).astype(np.float32)


class UniformRadialPolicy(RadialPolicy):
    def _sweep(self) -> np.ndarray:
        return np.linspace(
            0, 2 * np.pi, self.max_steps, endpoint=False, dtype=np.float32
        )


class VanDerCorputRadialPolicy(RadialPolicy):
    @staticmethod
    def _van_der_corput(n: int) -> np.ndarray:
        """Compute the n-th element of the base-2 van der Corput sequence."""
        vdc: float = 0.0
        denom: float = 1.0
        while n > 0:
            denom *= 2.0
            n, remainder = divmod(n, 2)
            vdc += remainder / denom
        return vdc

    def _sweep(self) -> np.ndarray:
        return np.array(
            [2.0 * np.pi * self._van_der_corput(i) for i in range(self.max_steps)],
            dtype=np.float32,
        )


class UncertaintyGreedyPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper, model: torch.nn.Module):
        super().__init__(action_mapper)
        self.model = model

    def act(self, observation: Observation, deterministic: bool = True) -> Action:
        uncertainties: np.ndarray = observation.get("uncertainties", None)
        if uncertainties is None:
            raise ValueError(
                "UncertaintyGreedyPolicy requires 'uncertainties' in the observation."
            )
        B, H, W = uncertainties.shape
        index: np.ndarray = uncertainties.reshape(B, H * W).argmax(axis=1)
        y, x = np.unravel_index(index, (H, W))
        c: float = (H - 1.0) / 2.0
        a0 = np.arctan2(y - c, x - c)
        a1 = a0 + np.pi
        angles: np.ndarray = np.stack([a0, a1], axis=-1).astype(np.float32) % (
            2 * np.pi
        )
        return self.action_mapper.from_angles(angles=angles)

    def reset(self) -> None:
        pass


class ModelPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper, model: torch.nn.Module):
        super().__init__(action_mapper)
        self.model = model

    def act(self, observation: Observation) -> Action:
        with torch.no_grad():
            return self.model(torch.from_numpy(observation)).cpu().numpy()
