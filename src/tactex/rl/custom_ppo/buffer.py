from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float
from torch import Tensor

from tactex.rl.custom_ppo.networks import PolicyInput
from tactex.rl.custom_ppo.objectives import compute_advantages


@dataclass
class RolloutMinibatch:
    observations: PolicyInput
    actions: Float[Tensor, " minibatch_size *actions_shape"]
    log_probs: Float[Tensor, " minibatch_size"]
    advantages: Float[Tensor, " minibatch_size"]
    returns: Float[Tensor, " minibatch_size"]
    terminated: Bool[Tensor, " minibatch_size"]


class RolloutBuffer:
    """
    Store one on-policy rollout of rays in chronological order.
    """

    rng: torch.Generator
    observations: list[PolicyInput]
    actions: list[Float[Tensor, " num_envs *actions_shape"]]
    log_probs: list[Float[Tensor, " num_envs"]]
    rewards: list[Float[Tensor, " num_envs"]]
    values: list[Float[Tensor, " num_envs"]]
    dones: list[Bool[Tensor, " num_envs"]]

    def __init__(
        self,
        num_envs: int,
        batch_size: int,
        minibatch_size: int,
        epochs_per_rollout: int,
        rng: torch.Generator,
    ):
        self.num_envs = num_envs
        self.batch_size = batch_size
        self.minibatch_size = minibatch_size
        self.epochs_per_rollout = epochs_per_rollout
        self.rng = rng

        self.reset()

    def reset(self) -> None:
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def add(
        self,
        observations: PolicyInput,
        actions: Float[Tensor, " num_envs *actions_shape"],
        log_probs: Float[Tensor, " num_envs"],
        rewards: Float[Tensor, " num_envs"],
        values: Float[Tensor, " num_envs"],
        dones: Bool[Tensor, " num_envs"],
    ) -> None:
        """
        Add a batch of transitions to the buffer. All inputs are GPU tensors and stay on the device.
        Args:
            observations: The observations for each environment.
            actions: The actions taken for each environment.
            log_probs: The log probabilities of the actions taken.
            rewards: The rewards received for each environment.
            values: The value estimates for each environment.
            dones: A boolean tensor indicating if the episode is done for each environment.
        """
        self.observations.append(observations)
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.rewards.append(rewards)
        self.values.append(values)
        self.dones.append(dones)

    def get_minibatch_indices(
        self, rng: torch.Generator, batch_size: int, minibatch_size: int
    ) -> list[torch.Tensor]:
        """
        Shuffle indices for one PPO epoch and split into minibatches.
        Args:
            rng: A torch.Generator for reproducibility.
            batch_size: The total number of samples in the batch.
            minibatch_size: The desired size of each minibatch.
        Returns:
            A list of tensors, each containing the indices for a minibatch.
        """
        assert batch_size % minibatch_size == 0, (
            "Batch size must be divisible by minibatch size."
        )

        num_minibatches = batch_size // minibatch_size
        indices = torch.randperm(
            batch_size, generator=rng, device=self.observations[0].grids.device
        ).reshape(num_minibatches, minibatch_size)

        return list(indices)

    def get_minibatches(
        self, next_value: Float[Tensor, " num_envs"], gamma: float, gae_lambda: float
    ) -> list[RolloutMinibatch]:
        """
        Compute advantages and returns. Get minibatches for one PPO rollout.
        Currently, returns one list of minibatches for epochs_per_rollout many epochs in one single list.
        MAYBE adapt this to call get_minibatches() in training for each epoch per rollout and return a list
        of minibatches for a single epoch only.
        Args:
            gamma: The discount factor.
            gae_lambda: The GAE lambda parameter.
        Returns:
            A list of RolloutMinibatch, each containing the data for a minibatch.
        """
        # Stack the lists into tensors
        grids = torch.cat([obs.grids for obs in self.observations])
        progress = torch.cat([obs.progress for obs in self.observations])
        actions = torch.stack(self.actions)
        log_probs = torch.stack(self.log_probs)
        rewards = torch.stack(self.rewards)
        values = torch.stack(self.values)
        dones = torch.stack(self.dones)

        advantages = compute_advantages(
            next_value=next_value,
            rewards=rewards,
            values=values,
            terminated=dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        returns = advantages + values

        actions = actions.flatten(0, 1)
        log_probs = log_probs.flatten(0, 1)
        advantages = advantages.flatten(0, 1)
        returns = returns.flatten(0, 1)
        dones = dones.flatten(0, 1)

        minibatches: list[RolloutMinibatch] = []
        for _ in range(self.epochs_per_rollout):
            minibatch_indices = self.get_minibatch_indices(
                rng=self.rng,
                batch_size=self.batch_size,
                minibatch_size=self.minibatch_size,
            )

            for indices in minibatch_indices:
                minibatches.append(
                    RolloutMinibatch(
                        observations=PolicyInput(grids[indices], progress[indices]),
                        actions=actions[indices],
                        log_probs=log_probs[indices],
                        advantages=advantages[indices],
                        returns=returns[indices],
                        terminated=dones[indices],
                    )
                )

        self.reset()  # Clear the buffer after creating minibatches

        return minibatches
