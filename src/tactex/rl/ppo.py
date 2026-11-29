import torch

from tactex.rl.buffer import RolloutBuffer
from tactex.rl.networks import ActorNetwork, CriticNetwork


class PPOAgent:
    def __init__(
        self,
        in_channels: int = 3,
        batch_size: int = 64,
        learning_rate: float = 1e-4,
        device: str = "cpu",
    ):

        self.device = torch.device(device)

        self.actor = ActorNetwork(in_channels=in_channels)
        self.critic = CriticNetwork(in_channels=in_channels)
        self.buffer = RolloutBuffer(batch_size=batch_size)

        self.optimizer_actor = torch.optim.Adam(
            self.actor.parameters(), lr=learning_rate
        )
        self.optimizer_critic = torch.optim.Adam(
            self.critic.parameters(), lr=learning_rate
        )
