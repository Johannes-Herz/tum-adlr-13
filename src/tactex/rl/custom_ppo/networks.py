from typing import NamedTuple

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Independent, VonMises
from torch.nn import functional as F

from tactex.rl.config import NetworkConfig
from tactex.rl.observation import Observation


class PolicyInput(NamedTuple):
    grids: Tensor  # (batch, channels, height, out_channels)
    progress: Tensor  # (batch, 1), or (batch, 0) when disabled


class _PPONetwork(nn.Module):
    """Build independent CNN and head weights for each PPO network."""

    def __init__(
        self, observation_space: gym.spaces.Dict, config: NetworkConfig, outputs: int
    ):
        super().__init__()
        self.use_progress = "progress" in config.observation_keys
        self.observation_keys = [k for k in config.observation_keys if k != "progress"]
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.observation_keys
        )
        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "tanh": nn.Tanh,
        }
        activation = activations[config.activation]

        cnn: list[nn.Module] = []
        in_channels = self.in_channels
        kernel = config.kernel_size
        for out_channels, stride in zip(
            config.cnn_channels_out, config.strides, strict=True
        ):
            cnn.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel,
                    stride=stride,
                    padding=kernel // 2,
                )
            )
            cnn.append(activation())
            in_channels = out_channels
        self.cnn = nn.Sequential(
            *cnn, nn.AdaptiveAvgPool2d(config.pool_size), nn.Flatten()
        )

        features = config.cnn_channels_out[-1] * config.pool_size**2 + int(
            self.use_progress
        )
        head: list[nn.Module] = []
        for out_channels in config.hidden_dims:
            head.extend([nn.Linear(features, out_channels), activation()])
            features = out_channels
        self.head = nn.Sequential(*head, nn.Linear(features, outputs))

    def _predict(self, observation: PolicyInput) -> Tensor:
        features = self.cnn(observation.grids)
        if self.use_progress:
            features = torch.cat((features, observation.progress), dim=1)
        return self.head(features)


class ActorNetwork(_PPONetwork):
    """Parameterize two circular distributions from the current reconstruction."""

    def __init__(self, observation_space: gym.spaces.Dict, config: NetworkConfig):
        super().__init__(observation_space, config, outputs=4)

    def prepare(self, obs: Observation, device: torch.device | str) -> PolicyInput:
        """Pack grid channels once for both networks, keeping progress scalar."""
        grids = np.concatenate([obs[key] for key in self.observation_keys], axis=1)
        return PolicyInput(
            torch.as_tensor(grids, dtype=torch.float32, device=device),
            torch.as_tensor(obs["progress"], dtype=torch.float32, device=device)
            if "progress" in obs
            else torch.empty((len(grids), 0), device=device),
        )

    def forward(self, observation: PolicyInput) -> Independent:
        mu, kappa = self._predict(observation).chunk(2, dim=-1)
        return Independent(VonMises(mu, F.softplus(kappa) + 1e-4), 1)


class CriticNetwork(_PPONetwork):
    """Estimate one expected return per observation."""

    def __init__(self, observation_space: gym.spaces.Dict, config: NetworkConfig):
        super().__init__(observation_space, config, outputs=1)

    def forward(self, observation: PolicyInput) -> Tensor:
        return self._predict(observation).squeeze(-1)
