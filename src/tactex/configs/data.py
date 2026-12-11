from typing import Self

from pydantic import (
    Field,
    model_validator,
)

from tactex.configs.file import FileConfig


class SplitLimits(FileConfig):
    """Configuration for dataset split limits."""

    train: int | None = Field(default=None, gt=0)
    val: int | None = Field(default=None, gt=0)
    test: int | None = Field(default=None, gt=0)


class DatasetRef(FileConfig):
    """Reference to a dataset with optional split limits."""

    name: str
    version: int = Field(default=1, gt=0)
    limits: SplitLimits = Field(default_factory=SplitLimits)


class DataConfig(FileConfig):
    """Which occupancy-grid datasets to load, at which resolution."""

    datasets: list[DatasetRef] = Field(min_length=1)
    resolution: int = Field(gt=0)
    in_memory: bool = Field(default=True)

    @property
    def label(self) -> str:
        return "+".join(d.name for d in self.datasets)

    @model_validator(mode="after")
    def _unique_datasets(self) -> Self:
        names: list[str] = [ref.name for ref in self.datasets]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate dataset names in data.datasets: {names}")
        return self
