import torch
from jaxtyping import Bool, Float
from torch import Tensor


# batch is basically the number of environments num_envs
@torch.inference_mode()
def compute_advantages(
    next_value: Float[Tensor, "batch"],
    next_terminated: Bool[Tensor, "batch"],
    rewards: Float[Tensor, "buffer_size batch"],
    values: Float[Tensor, "buffer_size batch"],
    terminated: Bool[Tensor, "buffer_size batch"],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Float[Tensor, "buffer_size batch"]:
    """Compute advantages and returns using Generalized Advantage Estimation (GAE).

    Args:
        next_value: The value of the next state.
        next_terminated: A boolean tensor indicating if the next state is terminated.
        rewards: The rewards for each step.
        values: The values for each step.
        terminated: A boolean tensor indicating if each step is terminated.
        gamma: The discount factor.
        gae_lambda: The GAE lambda parameter.

    Returns:
        The computed advantages.
    """

    T = values.shape[0]
    terminated = terminated.to(values.dtype)
    next_terminated = next_terminated.to(values.dtype)

    # Tensors of V(s_t+1) and d_t+1 for t=0,...,T-1 for entire batch
    next_values = torch.cat([values[1:], next_value.unsqueeze(0)], dim=0)
    next_terminated = torch.cat([terminated[1:], next_terminated.unsqueeze(0)], dim=0)

    # 1 - next_terminated is 1 if the next state is not terminal, 0 if it is terminal
    # deltas is the 1-step TD error for each step in the batch
    deltas = rewards + (1 - next_terminated) * gamma * next_values - values

    advantages = torch.zeros_like(rewards)
    advantages[-1] = deltas[-1]

    for s in reversed(range(T - 1)):
        advantages[s] = (
            deltas[s]
            + (1 - next_terminated[s]) * gamma * gae_lambda * advantages[s + 1]
        )

    return advantages
