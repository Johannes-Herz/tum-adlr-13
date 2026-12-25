from pathlib import Path

import numpy as np
import torch
from jaxtyping import Bool, Float
from torch import Tensor


def actor_checkpoint(run_dir: Path) -> Path:
    best = run_dir / "best.pt"
    return best if best.is_file() else run_dir / "ppo_actor.pt"


def grid_iou(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Threshold at 0.5, as in PPO training, and score each grid separately."""
    occupied = prediction > 0.5
    intersection = (occupied & target).sum(axis=(-2, -1))
    union = (occupied | target).sum(axis=(-2, -1))
    return intersection / np.maximum(union, 1)


@torch.no_grad()
def compute_advantages(
    next_value: Float[Tensor, " num_envs"],
    rewards: Float[Tensor, " buffer_size num_envs"],
    values: Float[Tensor, " buffer_size num_envs"],
    terminated: Bool[Tensor, " buffer_size num_envs"],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Float[Tensor, " buffer_size num_envs"]:
    """Compute advantages and returns using Generalized Advantage Estimation (GAE).

    Args:
        next_value: The value of the next state.
        rewards: The rewards for each step.
        values: The values for each step.
        terminated: A boolean tensor indicating if current step terminates the episode.
            Termination flag saved after env.step()
        gamma: The discount factor.
        gae_lambda: The GAE lambda parameter.

    Returns:
        The computed advantages.
    """

    T = values.shape[0]
    terminated = terminated.to(values.dtype)

    # Tensor of V(s_t+1) for t=0,...,T-1 for entire batch
    next_values = torch.cat([values[1:], next_value.unsqueeze(0)], dim=0)

    # 1 - terminated is 1 if the current state is not terminal, 0 if it is terminal
    # deltas is the 1-step TD error for each step in the batch
    deltas = rewards + (1.0 - terminated) * gamma * next_values - values

    advantages = torch.zeros_like(rewards)
    advantages[-1] = deltas[-1]

    for s in reversed(range(T - 1)):
        advantages[s] = (
            deltas[s] + (1.0 - terminated[s]) * gamma * gae_lambda * advantages[s + 1]
        )

    return advantages
