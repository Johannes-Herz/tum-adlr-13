from typing import Any

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.vector.utils import batch_space

from tactex.reconstruction.data import OccupancyGridDataset
from tactex.rl.actions import Action, ActionMapper
from tactex.rl.observation import ObservationMapper
from tactex.rl.rewards import RewardFunction
from tactex.rl.state import TactexState
from tactex.sensing.raycasting import cast, traverse
from tactex.typing import Ray2D, Traversal2D, TraversalGrid2D


class TactexEnv(gym.vector.VectorEnv):
    def __init__(
        self,
        num_envs: int,
        dataset: OccupancyGridDataset,
        reconstruction_model: torch.nn.Module,
        max_rays: int,
        reward_function: RewardFunction,
        action_mapper: ActionMapper,
        observation_mapper: ObservationMapper,
        resolution: int,
    ):
        super().__init__()
        self.num_envs: int = num_envs
        self.dataset: OccupancyGridDataset = dataset
        self.reconstruction_model: torch.nn.Module = reconstruction_model
        self.max_rays: int = max_rays
        self.reward_function: RewardFunction = reward_function

        self.action_mapper: ActionMapper = action_mapper
        self.single_action_space: gym.Space = self.action_mapper.space
        self.action_space = batch_space(self.single_action_space, num_envs)

        self.observation_mapper: ObservationMapper = observation_mapper
        self.single_observation_space: gym.Space = self.observation_mapper.space
        self.observation_space = batch_space(self.single_observation_space, num_envs)

        self.state: TactexState = None
        self.resolution: int = resolution

        self.metadata: dict = {"render_modes": ["human", "rgb_array"], "render_fps": 10}
        self.render_mode = "rgb_array"
        self._fig = None
        self._axes = None

    def _info(self) -> dict:
        return {
            "step": self.state.step,
            "max_steps": self.state.max_steps,
        }

    def _reconstruct(self, traversal_grids: TraversalGrid2D) -> np.ndarray:
        device = next(self.reconstruction_model.parameters()).device
        with torch.no_grad():
            x = torch.from_numpy(traversal_grids).to(device=device, dtype=torch.float32)
            predictions = torch.sigmoid(self.reconstruction_model(x)).cpu().numpy()
        return predictions

    def step(
        self, action: Action
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        B, _ = action.shape

        rays: Ray2D = self.action_mapper.to_rays(action=action)
        traversals: Traversal2D = traverse(rays=rays, resolution=self.resolution)
        traversal_grids: TraversalGrid2D = cast(
            occupancy_grids=self.state.occupancy_grids,
            traversals=traversals,
            num_rays=np.ones((B, 1)),
        )

        prev_state: TactexState = self.state.copy()
        self.state.update(traversal_grids=traversal_grids)
        self.state.predictions = self._reconstruct(
            traversal_grids=self.state.traversal_grids
        )

        endpoints = rays - self.resolution / 2
        angles_deg = np.degrees(np.arctan2(endpoints[..., 1], endpoints[..., 0]))
        self.state.ray_angles_deg = np.concatenate(
            [self.state.ray_angles_deg, angles_deg], axis=1
        )

        reward: np.ndarray = self.reward_function(
            prev_state=prev_state, next_state=self.state
        )
        terminated: bool = np.stack(
            [self.state.step >= self.state.max_steps] * B, axis=0
        )
        truncated: bool = np.stack([False] * B, axis=0)
        info = self._info()
        info["contact_hit"] = traversal_grids[:, 0].any(axis=(1, 2))

        return (
            self.observation_mapper.from_state(self.state),
            reward,
            terminated,
            truncated,
            info,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
        indices: np.ndarray | None = None,
    ) -> tuple[Any, dict]:
        super().reset(seed=seed, options=options)

        if indices is None:
            indices: np.ndarray = self.np_random.choice(
                len(self.dataset),
                size=self.num_envs,
                replace=len(self.dataset) < self.num_envs,
            )
        occupancy_grids: np.ndarray = self.dataset[indices].astype(np.bool)
        _zeros: np.ndarray = np.zeros_like(occupancy_grids)
        _ones: np.ndarray = np.ones_like(occupancy_grids)
        traversal_grids: np.ndarray = np.stack([_zeros, _zeros, _ones], axis=1).astype(
            np.bool
        )
        predictions: np.ndarray = self._reconstruct(traversal_grids=traversal_grids)
        self.state = TactexState(
            occupancy_grids,
            traversal_grids,
            predictions,
            step=0,
            max_steps=self.max_rays,
            ray_angles_deg=np.empty((len(indices), 0, 2)),
        )
        return self.observation_mapper.from_state(self.state), self._info()

    def close(self) -> None:
        pass

    def render(self, env_idx: int = 0) -> np.ndarray | None:
        if self.state is None or self.render_mode is None:
            return None

        gt = self.state.occupancy_grids[env_idx]  # (H, W)
        # traversal_grids: (3, H, W) -> [occupied, free, unknown]
        trav = self.state.traversal_grids[env_idx]  # (3, H, W)
        pred = self.state.predictions[env_idx, 0]  # (H, W)

        # Color-code traversal grid: occupied=red, free=white, unknown=gray
        sensed_rgb = np.full((*gt.shape, 3), 0.5, dtype=np.float32)
        sensed_rgb[trav[1] > 0] = [1.0, 1.0, 1.0]  # free
        sensed_rgb[trav[0] > 0] = [0.9, 0.2, 0.2]  # occupied/contact

        if self._fig is None:
            if self.render_mode == "rgb_array":
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                self._fig = Figure(figsize=(9, 3))
                FigureCanvasAgg(self._fig)
                self._axes = self._fig.subplots(1, 3)
            else:
                self._fig, self._axes = plt.subplots(1, 3, figsize=(9, 3))
            self._fig.tight_layout()

        titles = [
            "Ground Truth",
            f"Sensed (step {self.state.step}/{self.state.max_steps})",
            "Reconstruction",
        ]
        images = [gt, sensed_rgb, pred]
        cmaps = ["gray", None, "viridis"]

        for ax, img, title, cmap in zip(self._axes, images, titles, cmaps):
            ax.clear()
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis("off")

        if self.render_mode == "human":
            plt.pause(0.05)
            return None

        # "rgb_array"
        self._fig.canvas.draw()
        buf = np.asarray(self._fig.canvas.buffer_rgba())
        return buf[:, :, :3].copy()  # (H, W, 3) uint8
