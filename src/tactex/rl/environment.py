from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymansium.vector.utils import batch_space
from gymnasium import spaces

from tactex.sensing.raycasting import cast, rays_from_angles, traverse
from tactex.typing import OccupancyGrid2D

### ENVIRONMENT IS NOT BATCHED YET ###


### Batch Env not implemented yet. Placeholder ###
class BatchedGridEnv(gym.vector.VectorEnv):
    def __init__(
        self,
        num_envs: int,
        grids: OccupancyGrid2D,
        max_rays: int = 20,
        reconstruction: Callable | None = None,
        reward_scale: float = 100,
    ):
        super().__init__()
        self.num_envs = num_envs
        self.grids = grids
        self.grid_size = grids.shape[1]
        self.max_rays = max_rays
        self.reconstruction = reconstruction
        self.reward_scale = reward_scale

        # Two angles between 0 and 2pi
        self.single_action_space = spaces.Box(
            low=0.0, high=2 * np.pi, shape=(2,), dtype=np.float32
        )
        self.action_space = batch_space(self.single_action_space, n=num_envs)

        # Channel for free space, contact points, reconstruction
        self.single_observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, self.grid_size, self.grid_size),
            dtype=np.float32,
        )
        self.observation_space = batch_space(self.single_observation_space, n=num_envs)


class GridEnv(gym.Env):
    def __init__(
        self,
        grids: OccupancyGrid2D,
        max_rays: int = 20,
        reconstruction: Callable | None = None,
        reward_scale: float = 100,
    ):
        super().__init__()

        if not callable(reconstruction):
            raise TypeError("`reconstrucion` must be callable")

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
        # Add the batch and ray axes for one ray on the current grid.
        rays = rays_from_angles(action[None, None], self.grid_size)
        traversals = traverse(rays, self.grid_size)
        occupied, free, unknown = cast(self.gt_grid[None], traversals, np.array([[1]]))[
            0
        ]

        # Keep the first contacts and free cells observed across all rays.
        self.contacts |= occupied
        self.free_space |= free

    def _reconstruct(self):
        # Unet has 3 channels, occupied, free, unknown
        known = np.logical_or(self.contacts, self.free_space)
        unknown = np.logical_not(known)

        grid_info = np.stack((self.contacts, self.free_space, unknown)).astype(
            np.float32
        )

        ####### some placeholder for reconstruction = None

        return self.reconstruction(grid_info)

    def _compute_error(self) -> float:
        # MSE
        mse = np.mean((self.prediction - self.gt_grid) ** 2)
        return float(mse)

    def _compute_iou(self, prediction_threshold: float = 0.6) -> float:
        predicted = self.prediction >= prediction_threshold
        intersection = np.count_nonzero(predicted & self.gt_grid)
        union = np.count_nonzero(predicted | self.gt_grid)

        return float(intersection / union) if union else 1.0

    def _get_info(self) -> dict:
        # general useful information to return in reset() and step()
        # maybe add things like iou, observed cells (both free and contact)
        return {
            "num_rays": self.num_rays,
            "reconstruction_error": self.error,
            "iou": self.iou,
        }

    def reset(self, seed=None, options=None):  # Gymnasium expects options for reset
        super().reset(seed=seed)

        index = self.np_random.integers(len(self))
        # ground truth
        self.gt_grid = self.grids[index].astype(bool)

        self.free_space = np.zeros_like(self.gt_grid, dtype=bool)
        self.contacts = np.zeros_like(self.gt_grid, dtype=bool)

        self.num_rays = 0

        self.prediction = self._reconstruct()
        self.error = self._compute_error()
        self.iou = self._compute_iou()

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
        self.iou = self._compute_iou()

        # Error reconstruction error improvement
        reward = self.reward_scale * (old_error - self.error)

        terminated = self.num_rays >= self.max_rays

        truncated = False

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()
