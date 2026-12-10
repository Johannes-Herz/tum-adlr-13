import math

import torch
from jaxtyping import Float
from torch import Tensor
from torch.distributions import Independent


def calc_clipped_surrogated_objective(
    dist: Independent,
    minibatch_actions: Float[Tensor, " minibatch_size 2"],
    minibatch_advantages: Float[Tensor, " minibatch_size"],
    minibatch_log_probs: Float[Tensor, " minibatch_size"],
    clip_eps: float = 0.2,
    eps: float = 1e-8,
) -> Float[Tensor, ""]:
    """
    Calculate the clipped surrogate objective for PPO. Used for maximization with gradient ascent.

    Args:
        dist: The action distribution from the actor network.
        minibatch_actions: The actions taken in the environment.
        minibatch_advantages: The advantages computed for the actions.
        minibatch_log_probs: The log probabilities of the actions using the old policy.
        clip_eps: The clipping parameter for PPO.
        eps: Constant to avoid numerical issues.

    Returns:
        The mean clipped surrogate objective.
    """
    # Log prob of actions under current policy
    new_log_probs = dist.log_prob(minibatch_actions)

    # Compute probability ratio
    ratio = torch.exp(new_log_probs - minibatch_log_probs)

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


def calc_entropy_bonus(
    dist: Independent, entropy_coeff: float = 0.01
) -> Float[Tensor, ""]:
    """
    Calculate the entropy bonus for the policy.

    Args:
        dist: The action distribution for the current policy.
        entropy_coeff: Coefficient for entropy bonus in total loss.
    Returns:
        The mean entropy bonus.
    """

    ### For VonMises distribution, entropy() is not implemented in PyTorch ###
    return calc_von_mises_entropy(dist) * entropy_coeff
