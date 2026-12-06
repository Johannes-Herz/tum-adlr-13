import time

import torch

from tactex.rl.buffer import RolloutBuffer
from tactex.rl.environment import BatchedGridEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork
from tactex.rl.ppo import PPOAgent
from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.training import create_optimizer


class PPOTrainer:
    def __init__(self, args: PPOArgs):
        self.args = args
        self.run_name = (
            f"{args.wandb_project}_seed{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        )

        self.device = torch.device(args.device)

        self.envs = BatchedGridEnv(
            num_envs=args.num_envs,
            grids=None,  # Placeholder
            max_rays=20,
            reconstruction=None,  # Placeholder
            reward_scale=100,
        )
        self.num_envs = self.envs.num_envs

        self.action_shape = self.envs.single_action_space.shape
        self.observation_shape = self.envs.single_observation_space.shape

        self.batch_size = args.num_envs * args.num_steps_per_rollout

        self.actor = ActorNetwork(in_channels=self.observation_shape[0]).to(self.device)
        self.critic = CriticNetwork(in_channels=self.observation_shape[0]).to(
            self.device
        )
        self.optimizer, self.lr_scheduler = create_optimizer(
            actor=self.actor,
            critic=self.critic,
            num_rollouts=args.num_rollouts,
            initial_lr=args.initial_lr,
            end_lr=args.end_lr,
        )

        if self.batch_size % args.num_minibatches != 0:
            raise ValueError(
                f"Batch size {self.batch_size} is not divisible by number of minibatches {args.num_minibatches}"
            )
        self.buffer = RolloutBuffer(
            num_envs=self.num_envs,
            batch_size=self.batch_size,
            minibatch_size=self.batch_size // args.num_minibatches,
            epochs_per_rollout=args.epochs_per_rollout,
            rng=torch.Generator(device=self.device).manual_seed(args.seed),
        )

        self.agent = PPOAgent(
            actor=self.actor,
            critic=self.critic,
            buffer=self.buffer,
            envs=self.envs,
            device=self.device,
        )
