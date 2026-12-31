from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, PositiveInt, field_validator, model_validator

from tactex.configs import FileConfig
from tactex.configs.data import DataConfig as BaseDataConfig
from tactex.configs.data import SingleFileDataConfig
from tactex.configs.train import TrainConfig as BaseTrainConfig
from tactex.reconstruction.config import (
    ModelConfig as ReconstructionModelConfig,
)
from tactex.rl.registry import (
    ActionType,
    SB3FeatureExtractorType,
)


class ReconstructorConfig(FileConfig):
    """Configuration for a reconstructor module."""

    model: ReconstructionModelConfig


class _RewardTermBase(FileConfig):
    weight: float = Field(default=1.0, gt=0)


class IoURewardConfig(_RewardTermBase):
    soft: bool = Field(default=True)
    threshold: float = Field(default=0.5, gt=0, lt=1)
    eps: float = Field(default=1e-6, gt=0)


class MSERewardConfig(_RewardTermBase): ...


class EmptyRayRewardConfig(_RewardTermBase): ...


class StepRewardConfig(_RewardTermBase): ...


class RepeatRayRewardConfig(_RewardTermBase):
    tolerance_deg: float = Field(default=10.0, ge=0, le=180)


class NearContactRewardConfig(_RewardTermBase):
    threshold: float = Field(default=5.0, ge=0)


class RewardConfig(FileConfig):
    """Weighted sum of reward terms; a term left out (None) is off."""

    iou: IoURewardConfig | None = Field(default_factory=IoURewardConfig)
    mse: MSERewardConfig | None = None
    empty_ray: EmptyRayRewardConfig | None = None
    step: StepRewardConfig | None = None
    repeat_ray: RepeatRayRewardConfig | None = None
    near_contact: NearContactRewardConfig | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> Self:
        if all(getattr(self, name) is None for name in type(self).model_fields):
            raise ValueError("Reward needs at least one term.")
        return self


class ActionConfig(FileConfig):
    """Configuration for an action space."""

    type: ActionType = Field(default="absolute.angle")


class EnvConfig(FileConfig):
    """Configuration for a reinforcement learning environment."""

    num_envs: int = Field(default=1, gt=0)
    max_rays: int = Field(default=20, gt=0)


class _AlgorithmBase(FileConfig):
    """Fields shared by every algorithm."""

    learning_rate: float = Field(default=3e-4, gt=0)
    ckpt_path: str | Path | None = Field(default=None)


class _SB3Base(_AlgorithmBase):
    """Fields shared by the stable-baselines3 algorithms."""

    total_timesteps: int = Field(default=100_000, gt=0)
    batch_size: int = Field(default=256, gt=0)
    features_extractor: SB3FeatureExtractorType = Field(default="cnn")
    features_dim: int = Field(default=256, gt=0)


class SB3PPOConfig(_SB3Base):
    """stable-baselines3 PPO."""

    type: Literal["sb3.ppo"]
    n_steps: int = Field(default=2048, gt=0)
    ent_coef: float = Field(default=0.0, ge=0)


class SB3SACConfig(_SB3Base):
    """stable-baselines3 SAC."""

    type: Literal["sb3.sac"]
    learning_starts: int = Field(default=100, gt=0)
    buffer_size: int = Field(default=10_000, gt=0)
    ent_coef: float | str = Field(default="auto")

    @field_validator("ent_coef")
    @classmethod
    def _validate_ent_coef(cls, v: float | str) -> float | str:
        if isinstance(v, str) and not v.startswith("auto"):
            raise ValueError(
                f"ent_coef string must be 'auto' or 'auto_<init>', got {v!r}."
            )
        return v


class NetworkConfig(FileConfig):
    """CNN and MLP settings for one custom PPO network."""

    observation_keys: list[
        Literal["traversal_grids", "predictions", "uncertainties", "progress"]
    ] = Field(default=["traversal_grids", "predictions", "uncertainties", "progress"])
    cnn_channels_out: list[PositiveInt] = Field(default=[16, 32, 32], min_length=1)
    kernel_size: PositiveInt = 3
    strides: list[PositiveInt] = Field(default=[1, 2, 2])
    pool_size: PositiveInt = 8
    hidden_dims: list[PositiveInt] = Field(default=[256, 64, 64])
    activation: Literal["relu", "gelu", "silu", "tanh"] = "relu"

    @model_validator(mode="after")
    def _validate_network(self) -> Self:
        if len(self.cnn_channels_out) != len(self.strides):
            raise ValueError("Provide one stride per convolution.")
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for symmetric padding.")
        if not set(self.observation_keys) - {"progress"}:
            raise ValueError("At least one grid observation is required.")
        if len(set(self.observation_keys)) != len(self.observation_keys):
            raise ValueError("Observation keys must be unique.")
        return self


class CustomPPOConfig(_AlgorithmBase):
    """Additional settings for the custom PPO trainer."""

    type: Literal["custom.ppo"]
    n_steps: int = Field(default=128, gt=0)
    ent_coef: float = Field(default=0.0, ge=0)
    epochs_per_rollout: int = Field(default=4, gt=0)
    num_minibatches: int = Field(default=4, gt=0)
    num_rollouts: int = Field(default=50, gt=0)
    val_every: int = Field(
        default=5,
        ge=0,
        description="Validation interval in rollouts; 0 disables validation.",
    )
    end_lr: float = Field(default=1e-7, gt=0)
    clip_eps: float = Field(default=0.2, gt=0)
    vf_coeff: float = Field(default=0.2, ge=0)
    eps: float = Field(default=1e-8, gt=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    gamma: float = Field(default=0.99, ge=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    actor: NetworkConfig = Field(default_factory=NetworkConfig)
    critic: NetworkConfig = Field(default_factory=NetworkConfig)

    @model_validator(mode="before")
    @classmethod
    def _migrate_observation_keys(cls, data: dict) -> dict:
        """Read older YAMLs and checkpoints with flat observation keys."""
        if not isinstance(data, dict):
            return data
        data = data.copy()
        for role in ("actor", "critic"):
            key = f"{role}_observation_keys"
            if key in data and role not in data:
                data[role] = {"observation_keys": data.pop(key)}
        return data


type AlgorithmConfig = Annotated[
    SB3PPOConfig | SB3SACConfig | CustomPPOConfig, Field(discriminator="type")
]


class TrainConfig(BaseTrainConfig):
    """Configuration for training a reinforcement learning agent."""

    KIND = "rl"

    visualization_run_name: str | None = None
    visualization_index: int | None = Field(default=None, ge=0)
    ckpt_every: int = Field(
        default=10_000,
        ge=0,
        description="Checkpoint interval in environment transitions; custom PPO checks after completed rollouts. 0 disables periodic saves.",
    )
    video_every: int = Field(
        default=1_000,
        gt=0,
        description="Video interval in environment transitions; custom PPO checks after completed rollouts.",
    )

    data: BaseDataConfig
    algorithm: AlgorithmConfig
    reconstructor: ReconstructorConfig
    reward: RewardConfig = Field(default_factory=RewardConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)

    @property
    def is_sb3(self) -> bool:
        return self.algorithm.type.startswith("sb3.")

    @property
    def include_progress(self) -> bool:
        """SB3 always uses progress. Custom PPO shares the space across both networks."""
        cfg = self.algorithm
        if not isinstance(cfg, CustomPPOConfig):
            return True

        return (
            "progress" in cfg.actor.observation_keys
            or "progress" in cfg.critic.observation_keys
        )

    @model_validator(mode="after")
    def _validate_custom_ppo(self) -> Self:
        if not isinstance(self.algorithm, CustomPPOConfig):
            return self
        rollout_size = self.env.num_envs * self.algorithm.n_steps
        minibatch_size, remainder = divmod(rollout_size, self.algorithm.num_minibatches)
        if remainder:
            raise ValueError(
                f"Rollout size ({rollout_size}) must be divisible by "
                f"ppo.num_minibatches ({self.algorithm.num_minibatches})."
            )
        if minibatch_size < 2:
            raise ValueError("Custom PPO needs at least two transitions per minibatch.")
        return self

    @model_validator(mode="after")
    def _default_name(self) -> Self:
        if not self.name:
            timestamp: str = datetime.now().strftime("%Y%m%d_%H%M")
            self.name = (
                f"{self.algorithm.type}_{self.data.label}"
                f"_res{self.data.resolution}_{timestamp}"
            )
        return self

    @model_validator(mode="after")
    def _default_split_dir(self) -> Self:
        """Teammate's legacy convention: splits live in <ckpt>/../../splits/<name>/."""
        ckpt = self.reconstructor.model.ckpt_path
        if (
            isinstance(self.data, SingleFileDataConfig)
            and self.data.split_dir is None
            and ckpt is not None
            and not str(ckpt).startswith("wandb://")
        ):
            self.data.split_dir = Path(ckpt).parent.parent / "splits"
        return self
