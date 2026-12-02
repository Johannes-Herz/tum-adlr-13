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
        self._angles: np.ndarray = np.linspace(
            0.0, 2 * np.pi, self._max_steps, endpoint=False, dtype=np.float32
        )
        self._step: int = 0

    def act(self, observation: np.ndarray) -> TAction:
        B = observation.shape[0]
        start = self._angles[self._step % self._max_steps]
        end = (start + np.pi) % (2 * np.pi)
        self._step += 1
        return np.tile(np.array([start, end], dtype=np.float32), (B, 1))


class ModelPolicy[TAction: Action](TactexPolicy[TAction]):
    def __init__(self, action_space: gym.Space, model: torch.nn.Module):
        super().__init__(action_space)
        self.model = model

    def act(self, observation: np.ndarray) -> TAction:
        with torch.no_grad():
            return self.model(torch.from_numpy(observation)).cpu().numpy()
