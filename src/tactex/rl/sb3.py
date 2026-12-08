from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from tactex.rl.actions import Action
from tactex.rl.env import TactexEnv
from tactex.rl.observation import Observation


class TactexSB3Wrapper(VecEnv):
    """Adapts a Gymnasium VectorEnv (TactexEnv) to Stable-Baselines3's VecEnv API."""

    def __init__(self, env: TactexEnv):
        super().__init__(
            num_envs=env.num_envs,
            observation_space=env.single_observation_space,
            action_space=env.single_action_space,
        )
        self.env: TactexEnv = env
        self.actions: Action | None = None
        self.render_mode = getattr(self.env, "render_mode", None)

    def reset(self) -> Observation:
        observation, _ = self.env.reset(
            seed=self._seeds[0] if self._seeds is not None else None
        )
        return observation

    def step_async(self, actions: Action) -> None:
        self.actions: Action = actions

    def step_wait(
        self,
    ) -> tuple[Observation, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        observation, rewards, terminated, truncated, info = self.env.step(self.actions)
        dones: np.ndarray = terminated | truncated

        infos: list[dict[str, Any]] = [
            {
                **info,
                "TimeLimit.truncated": bool(truncated[i] and not terminated[i]),
            }
            for i in range(self.num_envs)
        ]

        if dones.any():
            for i in range(self.num_envs):
                if dones[i]:
                    infos[i]["terminal_observation"] = (
                        {k: v[i] for k, v in observation.items()}
                        if isinstance(observation, dict)
                        else observation[i]
                    )
            observation, _ = self.env.reset()

        return observation, rewards, dones, infos

    def close(self) -> None:
        self.env.close()

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        indices = self._get_indices(indices)
        return [getattr(self.env, attr_name) for _ in indices]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self.env, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: Any = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        indices = self._get_indices(indices)
        result = getattr(self.env, method_name)(*method_args, **method_kwargs)
        return [result for _ in indices]

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        indices = self._get_indices(indices)
        return [isinstance(self.env, wrapper_class) for _ in indices]

    def render(self) -> np.ndarray | None:
        return self.env.render()
