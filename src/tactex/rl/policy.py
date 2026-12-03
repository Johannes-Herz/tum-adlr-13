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

    @abstractmethod
    def predict(
        self, observation: Observation, deterministic: bool = True
    ) -> tuple[Action, None]:
        """SB3-compatible interface so baselines work with the same eval loop."""
        return self.act(observation=observation, deterministic=deterministic), None


class RandomPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper):
        super().__init__(action_mapper)

    def act(self, observation: Observation, deterministic: bool = True) -> Action:
        return self.action_space.sample()

    def reset(self) -> None:
        pass


class RadialSweepPolicy(TactexPolicy):
    def __init__(self, action_mapper: ActionMapper, max_steps: int):
        super().__init__(action_mapper)
        self._max_steps = max_steps
        self._starts: np.ndarray = np.linspace(
            -1.0, 1.0, self._max_steps, endpoint=False, dtype=np.float32
        )
        self._step: int = 0

    def act(self, observation: Observation) -> Action:
        B: int = observation.traversal_grids[0].shape[0]
        start = self._starts[self._step % len(self._starts)]
        self._step += 1
        return np.tile(np.array([start, 0.0], dtype=np.float32), (B, 1))

    def reset(self) -> None:
        self._step = 0


class Base2VanDerCorputPolicy(TactexPolicy[Action]):
    def __init__(self, action_mapper: ActionMapper, max_steps: int):
        super().__init__(action_mapper)
        self._max_steps = max_steps
        self._step: int = 0

    def act(self, observation: Observation) -> Action:
        B: int = observation.traversal_grids[0].shape[0]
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

    def reset(self) -> None:
        self._step = 0


class ModelPolicy(TactexPolicy[Action]):
    def __init__(self, action_mapper: ActionMapper, model: torch.nn.Module):
        super().__init__(action_mapper)
        self.model = model

    def act(self, observation: Observation) -> Action:
        with torch.no_grad():
            return self.model(torch.from_numpy(observation)).cpu().numpy()
