import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from tactex.rl.observation import Observation


class CNN(BaseFeaturesExtractor):
    """3x3 CNN that preserves thin 1-pixel rays and contact points."""

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        self.keys: list[str] = ["traversal_grids", "predictions", "uncertainties"]
        self.in_channels = sum(
            observation_space[k].shape[0] for k in self.keys
        )  # Total number of channels across all observation spaces

        self.cnn = nn.Sequential(
            nn.Conv2d(
                self.in_channels, 32, kernel_size=3, stride=2, padding=1
            ),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.cat(
                [
                    torch.as_tensor(observation_space[k].sample()[None]).float()
                    for k in self.keys
                ],
                dim=1,
            )
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten + 1, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: Observation) -> torch.Tensor:
        x = torch.cat([observations[k] for k in self.keys], dim=1)
        x = self.cnn(x)
        x = torch.cat([x, observations["progress"]], dim=1)
        return self.linear(x)
