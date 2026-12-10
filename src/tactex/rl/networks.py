import torch
from torch import nn
from torch.distributions import Independent, VonMises
from torch.nn import functional as F

# class FeatureExtractor(nn.Module):


class ActorNetwork(nn.Module):
    """Choose one start and one end angle from the current reconstruction."""

    def __init__(
        self,
        in_channels: int = 3,
    ):
        super().__init__()

        ### Right now just some random architecture !!!!!!!
        # Process sparse contact cells at full resolution before downsampling.
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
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

    def forward(self, observation: torch.Tensor):
        # input is (B, C=3, H, W) network out ((B, 4))
        mu, kappa = self.network(observation).chunk(2, dim=-1)
        kappa = F.softplus(kappa) + 1e-4
        angle_distribution = VonMises(mu, kappa)
        ### depending on distribution
        ### in the end should return action (two angles) of shape (B, 2) and the log_prob (B,)
        return Independent(angle_distribution, 1)


class CriticNetwork(nn.Module):
    """Estimate one expected return per observation."""

    def __init__(
        self,
        in_channels: int = 3,
    ):
        super().__init__()

        ### Right now just some random architecture !!!!!!!
        self.network = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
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

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        value = self.network(observation)
        return value.squeeze(-1)
