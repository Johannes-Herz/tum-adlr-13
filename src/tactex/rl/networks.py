import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Independent, VonMises
from torch.nn import functional as F

from tactex.rl.observation import Observation


def observation_to_tensor(observation: dict, keys: list[str]) -> torch.Tensor:
    """Convert a dictionary of observations to a tensor by concatenating the specified keys."""
    return torch.cat([observation[k] for k in keys], dim=1)


class ActorNetwork(nn.Module):
    """Choose one start and one end angle from the current reconstruction."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        observation_keys: list[str],
    ):
        super().__init__()

        self.observation_keys = observation_keys
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.observation_keys
        )

        ### Right now just some random architecture !!!!!!!
        # Process sparse contact cells at full resolution before downsampling.
        self.network = nn.Sequential(
            nn.Conv2d(self.in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

        ### 4 outputs to construct a distribution for both angles. gaussian: clip the ends or use tanh, beta: scalable (0, 1) but edge case 359° to 0°
        ### Think about a good distribution
        ### For now use VonMises distribution
        ### Note: jsut 4 outputs, or maybe angle dist. output for 2nd angle htat depends on 1st, as it is important for the 2nd angle,
        ### what the first one is, or does the model learn it on its own

    def forward(self, observation: Observation) -> Independent:
        x = observation_to_tensor(observation, self.observation_keys)
        # input is (B, C=3, H, W) network out ((B, 4))
        mu, kappa = self.network(x).chunk(2, dim=-1)
        kappa = F.softplus(kappa) + 1e-4
        angle_distribution = VonMises(mu, kappa)
        ### depending on distribution
        ### in the end should return action (two angles) of shape (B, 2) and the log_prob (B,)
        return Independent(angle_distribution, 1)


class CriticNetwork(nn.Module):
    """Estimate one expected return per observation."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        observation_keys: list[str],
    ):
        super().__init__()

        self.observation_keys = observation_keys
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.observation_keys
        )

        ### Right now just some random architecture !!!!!!!
        self.network = nn.Sequential(
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, observation: Observation) -> torch.Tensor:
        x = observation_to_tensor(observation, self.observation_keys)
        value = self.network(x)
        return value.squeeze(-1)
