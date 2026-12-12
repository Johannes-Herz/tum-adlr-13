from datetime import datetime
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from tactex.configs import FileConfig, ModelConfig
from tactex.configs.data import DataConfig as BaseDataConfig
from tactex.configs.train import TrainConfig as BaseTrainConfig
from tactex.reconstruction.config import (
    ModelConfig as ReconstructionModelConfig,
)
from tactex.rl.registry import (
    ActionType,
    AlgorithmType,
    ModelPolicyModelType,
    PolicyType,
    RewardType,
)


class ReconstructorConfig(FileConfig):
    """Configuration for a reconstructor module."""

    model: ReconstructionModelConfig


class RewardConfig(FileConfig):
    """Configuration for a reward function."""

    type: RewardType = Field(default="iou")
    soft: bool = Field(default=True)
    threshold: float | None = Field(default=None, gt=0, lt=1)
    empty_ray_penalty: float | None = Field(default=None, ge=0)
    eps: float = Field(default=1e-8, gt=0)
    scale: float = Field(default=1.0, gt=0)


class ActionConfig(FileConfig):
    """Configuration for an action space."""

    type: ActionType = Field(default="absolute.angle")


class DatasetConfig(FileConfig):
    """Configuration for a dataset."""

    from typing import Literal

    source: str = Field(default="shapenet")
    name: str | list[str]
    resolution: int = Field(default=64, gt=0)
    version: int = Field(default=1, gt=0)
    limits: dict[Literal["train", "val", "test"], int | None] = Field(
        default_factory=lambda: {"train": None, "val": None, "test": None}
    )
    in_memory: bool = Field(default=True)
    from_single_file: bool = Field(default=False)


class EnvConfig(FileConfig):
    """Configuration for a reinforcement learning environment."""

    num_envs: int = Field(default=1, gt=0)
    max_rays: int = Field(default=20, gt=0)
    sb3: bool = Field(default=False)


class PolicyModelConfig(ModelConfig):
    type: ModelPolicyModelType = Field(default="cnn")


class PolicyConfig(FileConfig):
    """Configuration for a reinforcement learning policy."""

    type: PolicyType = Field(default="random")
    deterministic: bool = Field(default=False)
    model: PolicyModelConfig | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_policy(self) -> Self:
        if self.type == "model" and self.model is None:
            raise ValueError(
                "Model configuration must be provided for 'model' policy type."
            )
        if self.model is not None and self.type != "sb3":
            self.type = "model"
        return self


class AlgorithmConfig(FileConfig):
    """Configuration for a reinforcement learning algorithm."""

    type: AlgorithmType = Field(default="ppo")
    sb3: bool = Field(default=False)
    ckpt_path: Path | None = Field(default=None)
    learning_rate: float = Field(default=3e-4, gt=0)
    n_steps: int = Field(default=2048, gt=0)
    batch_size: int = Field(default=256, gt=0)
    learning_starts: int = Field(default=100, gt=0)
    buffer_size: int = Field(default=10_000, gt=0)
    ent_coef: float | str = Field(default=0)  # Note: str for "auto" option in SAC

    @model_validator(mode="after")
    def _validate_ent_coef(self) -> Self:
        if isinstance(self.ent_coef, str):
            if self.type != "sac":
                raise ValueError(
                    f"ent_coef must be a float for '{self.type}', got '{self.ent_coef}'."
                )
            if not self.ent_coef.startswith("auto"):
                raise ValueError(
                    f"ent_coef string must be 'auto' or 'auto_<init>' for SAC, got '{self.ent_coef}'."
                )
        return self


class PPOConfig(FileConfig):
    """Additional settings for the custom PPO trainer."""

    custom: bool = Field(default=True)
    epochs_per_rollout: int = Field(default=4, gt=0)
    num_minibatches: int = Field(default=4, gt=0)
    num_rollouts: int = Field(default=50, gt=0)
    end_lr: float = Field(default=1e-7, gt=0)
    clip_eps: float = Field(default=0.2, gt=0)
    vf_coeff: float = Field(default=0.2, ge=0)
    eps: float = Field(default=1e-8, gt=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    gamma: float = Field(default=0.99, ge=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    actor_observation_keys: list[str] = Field(
        default=["traversal_grids", "predictions", "uncertainties"]
    )
    critic_observation_keys: list[str] = Field(
        default=["traversal_grids", "predictions", "uncertainties"]
    )


class TrainConfig(BaseTrainConfig):
    """Configuration for training a reinforcement learning agent."""

    KIND = "rl"

    video_every: int = Field(default=1_000, gt=0)
    total_timesteps: int = Field(default=100_000, gt=0)

    data: DatasetConfig = Field(default_factory=DatasetConfig)
    reconstructor: ReconstructorConfig = Field(default_factory=ReconstructorConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    algorithm: AlgorithmConfig = Field(default_factory=AlgorithmConfig)
    ppo: PPOConfig | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_sb3(self) -> Self:
        if self.env.sb3 != self.algorithm.sb3:
            raise ValueError(
                f"env.sb3 ({self.env.sb3}) and algorithm.sb3 ({self.algorithm.sb3}) must match."
            )
        if self.policy.type == "sb3" and not self.algorithm.sb3:
            raise ValueError("policy.type 'sb3' requires algorithm.sb3 = true.")
        return self

    @model_validator(mode="after")
    def _validate_custom_ppo(self) -> Self:
        if self.ppo is None or not self.ppo.custom:
            return self
        if self.algorithm.type != "ppo" or self.algorithm.sb3:
            raise ValueError(
                "ppo.custom requires algorithm.type 'ppo' and algorithm.sb3 = false."
            )

        rollout_size = self.env.num_envs * self.algorithm.n_steps
        minibatch_size, remainder = divmod(rollout_size, self.ppo.num_minibatches)
        if remainder:
            raise ValueError(
                f"Rollout size ({rollout_size}) must be divisible by "
                f"ppo.num_minibatches ({self.ppo.num_minibatches})."
            )
        if minibatch_size < 2:
            raise ValueError("Custom PPO needs at least two transitions per minibatch.")
        return self

    @model_validator(mode="after")
    def _default_name(self) -> Self:
        if not self.name:
            timestamp: str = datetime.now().strftime("%Y%m%d_%H%M")
            self.name = (
                f"{self.policy.type}_{self.algorithm.type}_{self.data.label}"
                f"_res{self.data.resolution}_{timestamp}"
            )
        return self
