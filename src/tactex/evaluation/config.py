from pathlib import Path
from typing import Annotated, Literal, Self

import torch
from pydantic import Field, field_serializer, field_validator, model_validator

from tactex.configs.data import DataConfig, PresplitDataConfig
from tactex.configs.file import FileConfig
from tactex.reconstruction.config import ModelConfig as ReconstructionModelConfig
from tactex.settings import get_settings

type RayType = Literal["random", "aimed", "radial.uniform", "radial.vandercorput"]

# Used as file and folder names.
type Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class _EvalConfigBase(FileConfig):
    """Fixed test settings, shared by everything that should be compared.

    Use a new `name` when changing them, since results of different settings are not
    comparable.
    """

    name: Name
    """Folder name of the results, e.g. 'v1-val'."""
    kind: Literal["reconstruction", "rl"]

    data: DataConfig
    """Evaluation data; independent of the data each model was trained on."""
    split: Literal["train", "val", "test"] = "val"
    """Choose models on 'val'; use 'test' only once, for the final model."""
    seed: int = 0
    """Seed for everything random, e.g. the rays."""

    ray_counts: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    """Numbers of rays after which the reconstruction is scored."""
    threshold: float | None = Field(default=None, gt=0, lt=1)
    """Probability above which a cell counts as occupied. None uses the best threshold
    saved in each checkpoint."""
    exclude_from_average: list[str] = Field(default_factory=list)
    """Categories that are listed but not averaged."""
    examples_per_category: int = Field(default=4, ge=0)
    """Shapes per category whose predictions are saved for figures."""

    batch_size: int = Field(default=64, gt=0)
    device: torch.device = Field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    @field_validator("device", mode="before")
    @classmethod
    def _parse_device(cls, v):
        if isinstance(v, str):
            return torch.device(v)
        return v

    @field_serializer("device")
    def _dump_device(self, v: torch.device) -> str:
        return str(v)

    @field_validator("ray_counts")
    @classmethod
    def _sort_ray_counts(cls, v: list[int]) -> list[int]:
        if len(v) != len(set(v)):
            raise ValueError(f"Duplicate ray counts: {v}")
        return sorted(v)

    @model_validator(mode="after")
    def _validate_excluded_categories(self) -> Self:
        unknown: set[str] = set(self.exclude_from_average) - set(self.categories)
        if unknown:
            raise ValueError(
                f"exclude_from_average has categories not in data: {sorted(unknown)}"
            )
        return self

    @property
    def categories(self) -> list[str]:
        if isinstance(self.data, PresplitDataConfig):
            return [ref.name for ref in self.data.datasets]
        return self.data.names

    @property
    def output_dir(self) -> Path:
        return get_settings().models_root / "evaluations" / self.kind / self.name


class ReconstructionEvalConfig(_EvalConfigBase):
    """Compares reconstruction models on the same rays."""

    kind: Literal["reconstruction"] = "reconstruction"

    models: dict[Name, str] = Field(min_length=1)
    """Short name and checkpoint of each model: a path relative to the models root, or
    'wandb://<entity>/<project>/<run id>:<alias>'."""
    rays: list[RayType] = Field(default=["random", "aimed"], min_length=1)
    """Ways of choosing the rays. None of them looks at the shape or the prediction, so
    every model gets the same rays."""

    @field_validator("rays")
    @classmethod
    def _unique_rays(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError(f"Duplicate ray types: {v}")
        return v


class RLEvalConfig(_EvalConfigBase):
    """Compares agents and baseline policies."""

    kind: Literal["rl"] = "rl"

    max_rays: int = Field(gt=0)
    """Rays per shape."""
    reconstructor: ReconstructionModelConfig | None = None
    """Reconstructor for the baselines; agents use the one they were trained with."""
    deterministic: bool = True
    """Use deterministic actions for learned policies."""

    @model_validator(mode="after")
    def _validate_ray_counts(self) -> Self:
        if self.ray_counts[-1] > self.max_rays:
            raise ValueError(
                f"ray_counts go up to {self.ray_counts[-1]}, but max_rays is {self.max_rays}."
            )
        return self


type EvalConfig = Annotated[
    ReconstructionEvalConfig | RLEvalConfig, Field(discriminator="kind")
]
