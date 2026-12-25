from dataclasses import dataclass

import torch


@dataclass
class PPOArgs:
    seed: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # Several isntances of the environment are run in parallel to collect experiences faster.
    # for Batching
    # -> batch_size = num_envs * num_steps_per_rollout
    num_envs: int = 64
    num_steps_per_rollout: int = 64
    # One phase = num_envs * num_steps_per_rollout

    max_episode_steps: int = 20
    num_minibatches: int = 4
    # -> minibatch_size = batch_size // num_minibatches
    epochs_per_rollout: int = 4
    num_rollouts: int = 50  # number of learning phases
    # epochs = epochs_per_rollout * num_rollouts

    # one learning phase = epochs_per_rollout * num_minibatches

    use_wandb: bool = True
    wandb_project: str = "ppo_agent"
    wandb_entity: str = "tum-adlr-13"

    initial_lr: float = 1e-4
    end_lr: float = 1e-7

    # Objective coefficients
    clip_eps: float = 0.2
    vf_coeff: float = 0.2
    entropy_coeff: float = 0.01
    eps: float = 1e-8  # mathematical constant to avoid numerical issues

    max_grad_norm: float = 0.5  # gradient clipping

    gamma: float = 0.99  # discount factor for future rewards
    gae_lambda: float = 0.95  # GAE lambda parameter

    reward_scale: float = 100.0  # scale rewards to avoid numerical issues

    unet_path: str = (
        "/home/tobias-witteler/models/shapenet/03797390_04225987/res064/v001/"
        "unet_037397390-04225987_sweep_20261128T133258Z_3krfu6jc/"
        "checkpoints_20261128T133258Z_3krfu6jc/best.pt"
    )
    grids_path: str | None = None  # optional override for a single category
