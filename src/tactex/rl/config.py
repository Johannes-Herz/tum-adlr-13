from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import torch
from pydantic import Field, field_serializer, field_validator, model_validator

from tactex.configs import FileConfig, ModelConfig
from tactex.configs.wandb import WandBConfig
from tactex.reconstruction.config import (
    ModelConfig as ReconstructionModelConfig,
)

# class FinetuneConfig(FileConfig):
#     """Configuration for finetuning a reconstructor module. Used for finteuning a reconstructor model or jointly training a reconstructor and a policy."""

#     every_n_rollouts: int = Field(default=10, gt=0)
#     gradient_steps: int = Field(default=10, gt=0)
#     batch_size: int = Field(default=32, gt=0)
#     buffer_size: int = Field(default=10_000, gt=0)
#     optimizer: ReconstructionOptimizerConfig | None = Field(default=None)
#     loss: ReconstructionLossConfig | None = Field(default=None)


class ReconstructorConfig(FileConfig):
    """Configuration for a reconstructor module."""

    model: ReconstructionModelConfig
    # finetune: FinetuneConfig | None = Field(default=None)


class RewardConfig(FileConfig):
    """Configuration for a reward function."""

    type: Literal["mse", "iou"] = Field(default="iou")
    soft: bool = Field(default=True)
    threshold: float | None = Field(default=None, gt=0, lt=1)
    empty_ray_penalty: float | None = Field(default=None, ge=0)
    eps: float = Field(default=1e-8, gt=0)


class ActionConfig(FileConfig):
    """Configuration for an action space."""

    type: Literal["absolute.angle", "relative.angle", "direction.vector"] = Field(
        default="absolute.angle"
    )


class DatasetConfig(FileConfig):
    """Configuration for a dataset."""

    name: str
    resolution: int = Field(default=64, gt=0)
    version: int = Field(default=1, gt=0)
    limits: dict[Literal["train", "val", "test"], int | None] = Field(
        default_factory=lambda: {"train": None, "val": None, "test": None}
    )
    in_memory: bool = Field(default=True)


class EnvConfig(FileConfig):
    """Configuration for a reinforcement learning environment."""

    num_envs: int = Field(default=1, gt=0)
    max_rays: int = Field(default=20, gt=0)
    sb3: bool = Field(default=False)


class PolicyModelConfig(ModelConfig):
    type: Literal["cnn"] = Field(default="cnn")
    # Add other model-specific fields here


class PolicyConfig(FileConfig):
    """Configuration for a reinforcement learning policy."""

    type: Literal[
        "random",
        "radial.random",
        "radial.uniform",
        "radial.vandercorput",
        "model",
        "sb3",
    ] = Field(default="radial.vandercorput")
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

    type: Literal["ppo", "sac"] = Field(default="ppo")
    sb3: bool = Field(default=False)
    checkpoint_path: Path | None = Field(default=None)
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


class TrainConfig(FileConfig):
    """Configuration for training a reinforcement learning agent."""

    name: str | None = Field(default=None)
    seed: int = Field(default=42, ge=0)
    device: torch.device = Field(
        default=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt_every: int = Field(default=10_000, ge=0)
    ckpt_path: Path | None = Field(default=None)
    video_every: int = Field(default=1_000, gt=0)
    total_timesteps: int = Field(default=100_000, gt=0)
    reconstructor: ReconstructorConfig = Field(default_factory=ReconstructorConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    algorithm: AlgorithmConfig = Field(default_factory=AlgorithmConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    wandb: WandBConfig | None = Field(default=None)

    @field_serializer("device")
    def _serialize_device(self, v: torch.device) -> str:
        return str(v)

    @field_validator("device", mode="before")
    def _validate_device(cls, v):
        if isinstance(v, str):
            return torch.device(v)
        return v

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
    def _default_name(self) -> Self:
        if not self.name:
            timestamp: str = datetime.now().strftime("%Y%m%d_%H%M")
            self.name: str = f"{self.policy.type}_{self.algorithm.type}_{self.dataset.name}_res{self.dataset.resolution}_{timestamp}"
        return self
