from collections.abc import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space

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

        if not callable(reconstruction):
            raise TypeError("`reconstrucion` must be callable")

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

        shape = (num_envs, self.grid_size, self.grid_size)
        self.gt_grid = np.zeros(shape, dtype=bool)
        self.contacts = np.zeros(shape, dtype=bool)
        self.free_space = np.zeros(shape, dtype=bool)
        self.prediction = np.zeros(shape, dtype=np.float32)
        self.num_rays = np.zeros(num_envs, dtype=np.int64)
        self.error = np.zeros(num_envs, dtype=np.float32)
        self.iou = np.zeros(num_envs, dtype=np.float32)
        self._ready = False

    def _get_obs(self) -> np.ndarray:
        return np.stack((self.free_space, self.contacts, self.prediction), axis=1)

    def _get_info(self) -> dict:
        # general useful information to return in reset() and step()
        # maybe add things like iou, observed cells (both free and contact)
        return {
            "num_rays": self.num_rays,
            "reconstruction_error": self.error,
            "iou": self.iou,
        }

    def _reconstruct(self, env_index: int) -> None:
        # For batched env, we need to reconstruct for each environment separately
        # use env_index

        # Unet has 3 channels: occupied, free, unknown
        known = np.logical_or(self.contacts[env_index], self.free_space[env_index])
        unknown = np.logical_not(known)

        grid_info = np.stack(
            (self.contacts[env_index], self.free_space[env_index], unknown), axis=1
        ).astype(np.float32)

        prediction = np.array(self.reconstruction(grid_info), dtype=np.float32)
        target = self.gt_grid[env_index]

        if prediction.shape != target.shape:
            raise ValueError(f"Expected reconstruction shape {target.shape}.")
        if not np.all((prediction >= 0.0) & (prediction <= 1.0)):
            raise ValueError("Reconstruction must contain probabilities in [0, 1].")

        self.prediction[env_index] = prediction
        self.error[env_index] = ((prediction - target) ** 2).mean(axis=(1, 2))

        predicted = prediction >= 0.5  # threshold
        intersection = np.count_nonzero(predicted & target, axis=(1, 2))
        union = np.count_nonzero(predicted | target, axis=(1, 2))
        self.iou[env_index] = np.divide(
            intersection,
            union,
            out=np.ones_like(union, dtype=np.float32),
            where=union > 0,
        )

        ####### some placeholder for reconstruction = None

    def _reset_env_index(self, env_index: np.array) -> None:
        index = self.np_random.integers(len(self.grids), size=len(env_index))
        # ground truth
        self.gt_grid[env_index] = self.grids[index].astype(bool)

        self.gt_grid[env_index] = self.grids[index]
        self.contacts[env_index] = False
        self.free_space[env_index] = False
        self.num_rays[env_index] = 0
        self._reconstruct(env_index)

    def reset(self, seed=None, options=None):  # Gymnasium expects options for reset
        super().reset(seed=seed)
        self._reset_env_index(np.arange(self.num_envs))
        self._ready = True
        return self._get_obs(), self._get_info()

    def step(self, actions: np.ndarray):
        if not self._ready:
            raise RuntimeError("Environment must be reset before stepping.")

        actions = np.asarray(actions, dtype=np.float32)
        if not self.action_space.contains(actions):
            raise ValueError("Invalid action.")

        rays = rays_from_angles(actions[:, None, :], self.grid_size)
        traversals = traverse(rays, self.grid_size)
        measurements = cast(
            self.gt_grid,
            traversals,
            np.ones((self.num_envs, 1), dtype=np.int64),
        )
        self.contacts |= measurements[:, 0]
        self.free_space |= measurements[:, 1]
        self.num_rays += 1

        old_error = self.error.copy()
        self._reconstruct(slice(None))
        reward = self.reward_scale * (old_error - self.error)
        terminated = self.num_rays >= self.max_rays
        truncated = np.zeros(self.num_envs, dtype=bool)

        # Preserve the final prediction and target before drawing the next grid.
        finished = np.flatnonzero(terminated)
        final = {}
        if finished.size:
            final_obs = self._get_obs()
            final_info = self._get_info()
            for i in finished:
                episode_info = {key: value[i] for key, value in final_info.items()}
                episode_info["ground_truth"] = self.gt_grid[i].copy()
                final = self._add_info(
                    final,
                    {
                        "final_observation": final_obs[i],
                        "final_info": episode_info,
                    },
                    i,
                )
            self._reset_env_index(finished)
        return (
            self._get_obs(),
            reward.astype(np.float32),
            terminated,
            truncated,
            self._get_info() | final,
        )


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
