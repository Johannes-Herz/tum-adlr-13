from typing import NamedTuple

import torch


class RolloutData(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor


class RolloutBuffer:
    """
    Store one on-policy rollout of rays in chronologiacal order
    """

    def __init__(self, batch_size: int):
        self.observations: list[torch.Tensor] = []
        self.actions: list[torch.Tensor] = []
        self.log_probs: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.values: list[torch.Tensor] = []
        self.dones: list[bool] = []  # terminal flags

        self.batch_size = batch_size

    def __len__(self) -> int:
        return len(self.observations)

    def generate_batch_indices(self):
        """Shuffle indices"""
        # for mini batch training
        indices = torch.randperm(len(self), device=self.observations[0].device)
        return indices.split(self.batch_size)

    def store_memory(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
        log_prob: torch.Tensor,
        reward: float,
        value: torch.Tensor,
        done: bool,
    ) -> None:
        self.observations.append(observation)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear_memory(self):
        self.observations.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def get_data(self):
        if not len(self):
            raise ValueError("Rollout buffer is empty, cannot get data from it.")
        device = self.observations[0].device
        return RolloutData(
            observations=torch.stack(self.observations),
            actions=torch.stack(self.actions),
            log_probs=torch.stack(self.log_probs),
            rewards=torch.tensor(self.rewards, dtype=torch.float32, device=device),
            values=torch.stack(self.values),
            dones=torch.tensor(self.dones, dtype=torch.bool, device=device),
        )
