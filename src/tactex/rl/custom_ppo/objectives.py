import math

import torch
from jaxtyping import Bool, Float
from torch import Tensor
from torch.distributions import Independent


def calc_clipped_surrogated_objective(
    ratio: Float[Tensor, " minibatch_size"],
    minibatch_advantages: Float[Tensor, " minibatch_size"],
    clip_eps: float = 0.2,
    eps: float = 1e-8,
) -> Float[Tensor, ""]:
    """
    Calculate the clipped surrogate objective for PPO. Used for maximization with gradient ascent.

    Args:
        ratio: Current policy probability divided by rollout policy probability.
        minibatch_advantages: The advantages computed for the actions.
        clip_eps: The clipping parameter for PPO.
        eps: Constant to avoid numerical issues.

    Returns:
        The mean clipped surrogate objective.
    """
    # Normalize advantages
    minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (
        minibatch_advantages.std() + eps
    )

    unclipped_objective = ratio * minibatch_advantages
    clipped_objective = (
        torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * minibatch_advantages
    )

    return torch.minimum(unclipped_objective, clipped_objective).mean()


def calc_value_func_loss(
    values: Float[Tensor, " minibatch_size"],
    minibatch_returns: Float[Tensor, " minibatch_size"],
    vf_coeff: float = 0.2,
) -> Float[Tensor, ""]:
    """
    Calculate the MSE value loss for the critic network.

    Args:
        values: Values predicted by the updated critic network.
        minibatch_returns: Target of critic update (is `advantages + values` of old critic).
        vf_coeff: Coefficient for value loss in total loss.

    Returns:
        The mean value loss.
    """
    return vf_coeff * torch.mean((minibatch_returns - values) ** 2)


def calc_von_mises_entropy(dist: Independent) -> Float[Tensor, ""]:
    """
    Calculate the entropy of a Von Mises distribution.

    Args:
        dist: The action distribution from the actor network.

    Returns:
        The joint mean entropy of the Von Mises distribution.
    """
    kappa = dist.base_dist.concentration
    i0e = torch.special.i0e(kappa)
    i1e = torch.special.i1e(kappa)

    entropy = math.log(2 * math.pi) + torch.log(i0e) + kappa * (1 - i1e / i0e)

    joint_entropy = torch.sum(entropy, dim=-1)  # Sum over the two angles
    return joint_entropy.mean()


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
