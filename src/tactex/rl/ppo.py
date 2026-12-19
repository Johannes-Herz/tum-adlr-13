import math

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from tactex.rl.buffer import RolloutBuffer, RolloutMinibatch
from tactex.rl.env import TactexEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork, PolicyInput
from tactex.rl.observation import Observation
from tactex.rl.utils import grid_iou


class PPOAgent:
    def __init__(
        self,
        actor: ActorNetwork,
        critic: CriticNetwork,
        buffer: RolloutBuffer,
        envs: TactexEnv,
        device: str = "cpu",
    ):

        self.device = torch.device(device)

        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.observation_keys = (
            self.actor.observation_keys
        )  # Assuming both actor and critic use the same keys
        self.buffer = buffer
        self.envs = envs

        self.step = 0

        observations, _ = self.envs.reset()
        self.next_observations = self._observations_to_tensor(observations)

    def _observations_to_tensor(self, observations: Observation) -> PolicyInput:
        grids = np.concatenate(
            [observations[key] for key in self.observation_keys],
            axis=1,
        )
        return PolicyInput(
            torch.as_tensor(grids, dtype=torch.float32, device=self.device),
            torch.as_tensor(
                observations["progress"], dtype=torch.float32, device=self.device
            ),
        )

    @torch.no_grad()
    def choose_action(
        self, observations: PolicyInput
    ) -> tuple[
        Float[Tensor, " num_envs 2"],
        Float[Tensor, " num_envs"],
        Float[Tensor, " num_envs"],
    ]:
        """
        Choose an action based on the current observations and compute the corresponding log probability
        and value.
        Args:
            observations: The current observations from the environment.
        """
        angle_distribution = self.actor(observations)
        actions = angle_distribution.sample()
        # Map from -pi, pi to 0, 2*pi
        actions = torch.remainder(actions, 2 * math.pi)

        log_probs = angle_distribution.log_prob(
            actions
        )  # Joint log probability of both angles (one action)

        values = self.critic(observations)

        return actions, log_probs, values

    def sample_angles(self, observations: Observation) -> np.ndarray:
        inputs = self._observations_to_tensor(observations)
        return self.actor.predict_angles(inputs).cpu().numpy()

    def step_env(self) -> dict:
        """
        Single step in the environment and store the transition in the buffer.
        """
        observations = self.next_observations
        actions, log_probs, values = self.choose_action(observations)

        # PPO stores the original sample so log_prob uses the same coordinates.
        angles = self.actor.ray_angles(actions)
        env_action = self.envs.action_mapper.from_angles(angles.cpu().numpy())

        # Step the environment
        next_observations, rewards, terminateds, truncateds, infos = self.envs.step(
            env_action
        )

        # Measure each reconstruction against its target before any reset.
        infos["iou_per_env"] = grid_iou(
            next_observations["predictions"][:, 0], self.envs.state.occupancy_grids
        ).astype(np.float32)

        # Convert to tensors
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        terminateds = torch.as_tensor(terminateds, dtype=torch.bool, device=self.device)
        truncateds = torch.as_tensor(truncateds, dtype=torch.bool, device=self.device)

        if (truncateds == True).any():
            raise NotImplementedError("Truncated episodes not implemented yet.")

        # Store the transition in the buffer
        self.buffer.add(
            observations=observations,
            actions=actions,
            log_probs=log_probs,
            rewards=rewards,
            values=values,
            dones=terminateds,
        )

        if (terminateds == True).any():
            infos["final_observation"] = next_observations
            infos["_final_info"] = terminateds.cpu().numpy()
            infos["final_info"] = {
                "ground_truth": self.envs.state.occupancy_grids,
            }
            # Reset the environment, all envs have same episode length
            next_observations, _ = self.envs.reset()

        # Save only observations that are needed for current PPO config as a tensor
        next_observations = self._observations_to_tensor(next_observations)
        self.next_observations = next_observations

        self.step += 1

        return infos

    def get_minibatches(
        self, gamma: float, gae_lambda: float
    ) -> list[RolloutMinibatch]:
        """
        Generate minibatches from the buffer.
        """
        with torch.no_grad():
            next_value = self.critic(self.next_observations)

        minibatches = self.buffer.get_minibatches(
            next_value=next_value, gamma=gamma, gae_lambda=gae_lambda
        )

        return minibatches
