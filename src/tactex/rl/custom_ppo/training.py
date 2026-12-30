import torch
from torch import nn
from torch.optim.lr_scheduler import LinearLR

from tactex.rl.custom_ppo.networks import ActorNetwork, CriticNetwork


def create_optimizer(
    actor: ActorNetwork,
    critic: CriticNetwork,
    num_rollouts: int,
    initial_lr: float,
    end_lr: float,
) -> tuple[torch.optim.Adam, LinearLR]:
    """
    Create SHARED optimizer for the actor and critic networks with a linear learning rate scheduler.
    Args:
        actor: The actor network.
        critic: The critic network.
        num_rollouts: Total number of rollouts for training, is the number of learning phases.
        initial_lr: Initial learning rate.
        end_lr: Final learning rate after decay.
    Returns:
        A tuple containing the shared optimizer and learning rate scheduler.
    """
    optimizer = torch.optim.Adam(
        nn.ModuleList([actor, critic]).parameters(),
        lr=initial_lr,
        eps=1e-5,
        maximize=True,
    )

    scheduler = LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=end_lr / initial_lr,
        total_iters=num_rollouts,
    )

    return optimizer, scheduler
