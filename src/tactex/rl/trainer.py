import time

import torch
from jaxtyping import Float
from torch import Tensor, nn

from tactex.rl.buffer import RolloutBuffer, RolloutMinibatch
from tactex.rl.environment import BatchedGridEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork
from tactex.rl.ppo import PPOAgent
from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.ppo_objectives import (
    calc_clipped_surrogated_objective,
    calc_entropy_bonus,
    calc_value_func_loss,
)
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

        self.num_steps_per_rollout = args.num_steps_per_rollout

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

    def rollout_phase(self) -> None:
        """
        Rollout phase: Collects new experiences from the environment and stores them in the buffer.
        Uses PPOAgent's step_env() to step through environments
        """
        for step in range(self.num_steps_per_rollout):
            infos = self.agent.step_env()

    def compute_ppo_objectives(self, minibatch: RolloutMinibatch) -> Float[Tensor, ""]:
        angle_distribution = self.agent.actor(minibatch.observations)
        values = self.agent.critic(minibatch.observations)

        clipped_surrogate_objective = calc_clipped_surrogated_objective(
            dist=angle_distribution,
            minibatch_actions=minibatch.actions,
            minibatch_advantages=minibatch.advantages,
            minibatch_log_probs=minibatch.log_probs,
            clip_eps=self.args.clip_eps,
            eps=self.args.eps,
        )

        value_func_loss = calc_value_func_loss(
            values=values,
            minibatch_returns=minibatch.returns,
            vf_coeff=self.args.vf_coeff,
        )

        entropy_bonus = calc_entropy_bonus(
            dist=angle_distribution,
            entropy_coeff=self.args.entropy_coeff,
        )

        total_objective = clipped_surrogate_objective - value_func_loss + entropy_bonus

        return total_objective

    def learning_phase(self) -> None:
        """
        Learning phase: Updates the policy and value networks using the experiences stored in the buffer.
            - Generates minibatches from buffer
            - Computes objective functions (policy loss, value loss, entropy bonus) and performs optimization step
            - Clips gradient
            - Takes learning rate step
        """

        minibatches = self.agent.get_minibatches(gamma=0.99, gae_lambda=0.95)
        for minibatch in minibatches:
            objective = self.compute_ppo_objectives(minibatch)
            objective.backward()
            nn.utils.clip_grad_norm_(
                list(self.agent.actor.parameters())
                + list(self.agent.critic.parameters()),
                max_norm=self.args.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
        self.lr_scheduler.step()
