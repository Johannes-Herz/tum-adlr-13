from math import pi, tau
from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Independent, VonMises
from torch.nn import functional as F

from tactex.rl.observation import Observation


class PolicyInput(NamedTuple):
    grids: Tensor  # (batch, channels, height, width)
    progress: Tensor  # (batch, 1)


class ActorNetwork(nn.Module):
    """Choose start and end angles given the reconstruction and ray budget."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        observation_keys: list[str],
        *,
        radial_offset: bool = False,
    ):
        super().__init__()
        self.radial_offset = radial_offset
        self.observation_keys = [k for k in observation_keys if k != "progress"]
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.observation_keys
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(self.in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 8 * 8 + 1, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 4),
        )

    def load_checkpoint(self, checkpoint: dict) -> None:
        self.load_state_dict(checkpoint["model_state_dict"])
        # Earlier checkpoints sampled two absolute angles.
        self.radial_offset = checkpoint.get("radial_offset", False)

    def ray_angles(self, actions: Tensor) -> Tensor:
        """Decode policy samples only at the environment boundary."""
        if self.radial_offset:
            start, offset = actions.unbind(dim=-1)
            actions = torch.stack((start, start + pi + offset), dim=-1)
        return actions.remainder(tau)

    def predict_angles(
        self, observation: PolicyInput, deterministic: bool = False
    ) -> Tensor:
        dist = self(observation)
        return self.ray_angles(dist.base_dist.loc if deterministic else dist.sample())

    def prepare(self, obs: Observation, device: torch.device | str) -> PolicyInput:
        """Pack grid channels once for both networks, keeping progress scalar."""
        grids = np.concatenate([obs[key] for key in self.observation_keys], axis=1)
        return PolicyInput(
            torch.as_tensor(grids, dtype=torch.float32, device=device),
            torch.as_tensor(obs["progress"], dtype=torch.float32, device=device),
        )

    def forward(self, observation: PolicyInput) -> Independent:
        features = self.cnn(observation.grids)
        features = torch.cat((features, observation.progress), dim=1)
        mu, kappa = self.head(features).chunk(2, dim=-1)
        return Independent(VonMises(mu, F.softplus(kappa) + 1e-4), 1)


class CriticNetwork(nn.Module):
    """Estimate the remaining return given the reconstruction and ray budget."""

    def __init__(self, observation_space: gym.spaces.Dict, observation_keys: list[str]):
        super().__init__()
        self.observation_keys = [k for k in observation_keys if k != "progress"]
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.observation_keys
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(self.in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 8 * 8 + 1, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, observation: PolicyInput) -> Tensor:
        features = self.cnn(observation.grids)
        features = torch.cat((features, observation.progress), dim=1)
        return self.head(features).squeeze(-1)
