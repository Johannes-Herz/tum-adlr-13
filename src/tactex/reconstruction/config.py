from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from tactex.configs import (
    FileConfig,
)
from tactex.configs import ModelConfig as BaseModelConfig
from tactex.configs import TrainConfig as BaseTrainConfig
from tactex.configs.data import PresplitDataConfig, SingleFileDataConfig
from tactex.reconstruction.metrics import MetricName
from tactex.reconstruction.registry import (
    LossType,
    LRSchedulerType,
    ModelType,
    OptimizerType,
)


class _DataLoaderBase(FileConfig):
    """Dataloader settings for reconstruction training."""

    max_rays: int = Field(default=100, gt=0)
    """Most rays per shape (inclusive)."""
    few_rays: int = Field(default=20, ge=0)
    """Upper end of the low ray counts (0 to few_rays). Should match env.max_rays in RL."""
    few_rays_share: float = Field(default=0.75, ge=0, le=1)
    """Share of shapes with 0 to few_rays rays. The others get few_rays + 1 to max_rays."""
    random_fraction: float = Field(default=0.2, ge=0, le=1)
    """Share of rays between two random points, which can miss the grid. The others are
    aimed at the grid."""
    batch_size: int = Field(default=32, gt=0)
    num_workers: int = Field(default=4, ge=0)
    augment: bool = False
    """Randomly mirror and rotate training shapes by multiples of 90 degrees."""

    @model_validator(mode="after")
    def _validate_ray_counts(self) -> Self:
        if self.few_rays >= self.max_rays:
            raise ValueError(
                f"few_rays ({self.few_rays}) must be smaller than max_rays ({self.max_rays})."
            )
        return self


class _PresplitDataConfig(PresplitDataConfig, _DataLoaderBase):
    """Pre-split datasets (datasets/<name>/resXXX/vXXX/<split>.npy) plus loader settings."""


class _SingleFileDataConfig(SingleFileDataConfig, _DataLoaderBase):
    """Single-file datasets (occupancy_grid.npy + split_indices.npz) plus loader settings."""


type DataConfig = Annotated[
    _PresplitDataConfig | _SingleFileDataConfig, Field(discriminator="type")
]


class ModelConfig(BaseModelConfig):
    """Configuration for the model architecture."""

    type: ModelType = Field(default="unet")
    in_channels: int = Field(default=3, gt=0)
    out_channels: int = Field(default=1, gt=0)
    widths: list[int] | None = Field(default=None, min_length=1)
    depth: int | None = Field(default=None, gt=0)
    base_width: int | None = Field(default=None, gt=0)
    max_width: int | None = Field(default=None, gt=0)
    kernel_size: int = Field(default=3, gt=0)
    n_blocks: int = Field(default=1, gt=0)

    @model_validator(mode="after")
    def _validate_architecture(self) -> Self:
        if self.ckpt_path is not None:
            return self
        has_widths: bool = self.widths is not None
        has_depth: bool = self.depth is not None and self.base_width is not None
        if has_widths == has_depth:
            raise ValueError(
                "Specify either 'widths' or both 'depth' and 'base_width' (not both)."
            )
        return self


class OptimizerConfig(FileConfig):
    """Configuration for optimization and training."""

    type: OptimizerType = Field(default="adam")
    lr: float = Field(default=0.001, gt=0)
    weight_decay: float = Field(default=0.0001, ge=0)
    warmup_steps: int = Field(default=0, ge=0)
    grad_clip: float = Field(default=0.5, gt=0)


class LRSchedulerConfig(FileConfig):
    """Configuration for learning rate scheduler."""

    type: LRSchedulerType | None = Field(default="reduce_on_plateau")
    step_size: int = Field(default=10, gt=0)
    gamma: float = Field(default=0.1, gt=0)
    factor: float = Field(default=0.1, gt=0)
    patience: int = Field(default=10, ge=0)
    mode: Literal["min", "max"] = Field(default="min")
    min_lr: float = Field(default=1e-6, gt=0)


class LossConfig(FileConfig):
    """Configuration for the loss function."""

    type: LossType = Field(default="bce")
    bce_weight: float = Field(default=0.5, gt=0)
    eps: float = Field(default=1e-8, gt=0)


class MetricConfig(FileConfig):
    """Configuration for metrics."""

    threshold: float = Field(default=0.5, gt=0)
    names: list[MetricName] | None = Field(default=None)


class TrainConfig(BaseTrainConfig):
    """Configuration for the training process."""

    KIND = "reconstruction"

    image_every: int = Field(default=10, ge=0)
    num_images: int = Field(default=10, gt=0)

    epochs: int = Field(default=10, gt=0)
    use_amp: bool = Field(default=True)
    early_stopping_patience: int | None = Field(default=None, gt=0)
    early_stopping_metric: str = Field(default="val/boundary_f1")
    early_stopping_mode: Literal["min", "max"] = Field(default="max")

    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = Field(default_factory=LRSchedulerConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    metrics: MetricConfig = Field(default_factory=MetricConfig)

    @model_validator(mode="after")
    def _validate_model_resolution(self) -> Self:
        if self.model.ckpt_path is not None:
            return self

        depth: int = (
            len(self.model.widths)
            if self.model.widths is not None
            else self.model.depth
        )
        divisor: int = 2 ** (depth - 1)
        if self.data.resolution % divisor != 0:
            raise ValueError(
                f"data.resolution ({self.data.resolution}) must be divisible by 2**(depth - 1) = {divisor} for depth={depth}"
            )
        return self

    @model_validator(mode="after")
    def _default_name(self) -> Self:
        if not self.name:
            mode: Literal["sweep", "train"] = (
                "sweep" if self.sweep is not None else "train"
            )
            timestamp: str = datetime.now().strftime("%Y%m%d_%H%M")
            self.name: str = f"{self.model.type}_{self.data.label}_res{self.data.resolution}_{mode}_{timestamp}"
        return self
