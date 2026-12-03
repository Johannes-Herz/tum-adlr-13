from abc import ABC, abstractmethod

import gymnasium as gym
import numpy as np
import torch

from tactex.rl.actions import Action


class TactexPolicy[TAction: Action](ABC):
    def __init__(self, action_space: gym.Space):
        self.action_space: gym.Space = action_space

    @abstractmethod
    def act(self, observation: np.ndarray) -> TAction: ...

    def __call__(self, observation: np.ndarray) -> TAction:
        return self.act(observation)

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[TAction, None]:
        """SB3-compatible interface so baselines work with the same eval loop."""
        return self.act(observation), None


class RandomPolicy[TAction: Action](TactexPolicy[TAction]):
    def act(self, observation: np.ndarray) -> TAction:
        return self.action_space.sample()


class RadialSweepPolicy[TAction: Action](TactexPolicy[TAction]):
    def __init__(self, action_space: gym.Space, max_steps: int):
        super().__init__(action_space)
        self._max_steps = max_steps
        self._starts: np.ndarray = np.linspace(
            -1.0, 1.0, self._max_steps, endpoint=False, dtype=np.float32
        )
        self._step: int = 0

    def act(self, observation: np.ndarray) -> TAction:
        B = observation.shape[0]
        start = self._starts[self._step % len(self._starts)]
        self._step += 1
        return np.tile(np.array([start, 0.0], dtype=np.float32), (B, 1))


class Base2VanDerCorputPolicy[TAction: Action](TactexPolicy[TAction]):
    def __init__(self, action_space: gym.Space, max_steps: int):
        super().__init__(action_space)
        self._max_steps = max_steps
        self._step: int = 0

    def act(self, observation: np.ndarray) -> TAction:
        B = observation.shape[0]
        start = 2 * self._van_der_corput(self._step % self._max_steps) - 1.0
        self._step += 1
        return np.tile(np.array([start, 0.0], dtype=np.float32), (B, 1))

    @staticmethod
    def _van_der_corput(n: int) -> float:
        """Compute the n-th element of the base-2 van der Corput sequence."""
        vdc: float = 0.0
        denom: float = 1.0
        while n > 0:
            denom *= 2.0
            n, remainder = divmod(n, 2)
            vdc += remainder / denom
        return vdc


class ModelPolicy[TAction: Action](TactexPolicy[TAction]):
    def __init__(self, action_space: gym.Space, model: torch.nn.Module):
        super().__init__(action_space)
        self.model = model

    def act(self, observation: np.ndarray) -> TAction:
        with torch.no_grad():
            return self.model(torch.from_numpy(observation)).cpu().numpy()
