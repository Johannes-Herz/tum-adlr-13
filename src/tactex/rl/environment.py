from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tactex.typing import OccupancyGrid2D


class GridEnv(gym.Env):
    def __init__(
        self,
        grids: OccupancyGrid2D,
        max_rays: int = 20,
        reconstruction: Callable | None = None,
        reward_scale: float = 100,
    ):
        super().__init__()

        self.grids = grids
        self.grid_size = grids.shape[1]
        self.max_rays = max_rays
        self.reconstruction = reconstruction
        self.reward_scale = reward_scale

        # Two angles between 0 and 2pi
        self.action_space = spaces.Box(
            low=0.0, high=2 * np.pi, shape=(2,), dtype=np.float32
        )

        # Channel for free space, contact points, reconstruction
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, self.grid_size, self.grid_size),
            dtype=np.float32,
        )

    def __len__(self):
        return len(self.grids)

    def _get_obs(self):
        # maybe add remaining budget of ray casts
        return np.stack([self.free_space, self.contacts, self.prediction]).astype(
            np.float32
        )

    def _cast_ray(self, action: np.ndarray) -> None:
        ### cast ray, maybe adapt ray caster so it is simpler to call it
        return

    def _reconstruct():
        return

    def _compute_error(self) -> float:
        # MSE
        mse = np.mean((self.prediction - self.gt_grid) ** 2)
        return float(mse)

    def _get_info(self) -> dict:
        # general useful information to return in reset() and step()
        # maybe add things like iou, observed cells (both free and contact)
        return {
            "num_rays": self.num_rays,
            "reconstruction_erro": self.error,
        }

    def reset(self, seed=None):
        super().reset(seed=seed)

        index = self.np_random.integers(len(self))
        # ground truth
        self.gt_grid = self.grids[index].astype(np.float32)

        self.free_space = np.zeros_like(self.gt_grid)
        self.contacts = np.zeros_like(self.gt_grid)

        self.num_rays = 0

        self.prediction = self._reconstruct()
        self.error = self._compute_error()

        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.num_rays >= self.max_rays:
            raise RuntimeError("Episode ended.")

        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Invalid action.")

        self._cast_ray(action=action)

        old_error = self.error

        self.num_rays += 1

        self.prediction = self._reconstruct()
        self.error = self._compute_error()

        # Error reconstruction error improvement
        reward = self.reward_scale * (old_error - self.error)

        terminate = self.num_rays >= self.max_rays

        return self._get_obs(), float(reward), terminate, self._get_info()
