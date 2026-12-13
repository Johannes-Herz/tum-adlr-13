from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, Literal, Self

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


class _DataBase(FileConfig, ABC):
    resolution: int = Field(gt=0)
    in_memory: bool = True

    @property
    @abstractmethod
    def label(self) -> str:
        """Short name for run directories, e.g. '03624134' or '03797390+04225987'."""


class PresplitDataConfig(_DataBase):
    type: Literal["presplit"] = "presplit"
    datasets: list[DatasetRef] = Field(min_length=1)

    @property
    def label(self) -> str:
        return "+".join(ref.name for ref in self.datasets)

    @model_validator(mode="after")
    def _unique_datasets(self) -> Self:
        names: list[str] = [ref.name for ref in self.datasets]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate dataset names in data.datasets: {names}")
        return self


class SingleFileDataConfig(_DataBase):
    """Teammate's layout: full_grid/<source>/<name>/resXXX/vXXX/occupancy_grid.npy,
    rows from <split_dir>/<name>/split_indices.npz."""

    type: Literal["single_file"] = "single_file"
    source: str = Field(default="shapenet")
    name: str | list[str]
    version: int = Field(default=1, gt=0)
    limits: SplitLimits = Field(default_factory=SplitLimits)
    split_dir: Path | None = (
        None  # legacy: e.g. reconstruction/<label>/splits (relative to models_root)
    )

    @property
    def names(self) -> list[str]:
        return [self.name] if isinstance(self.name, str) else self.name

    @property
    def label(self) -> str:
        return "+".join(self.names)


type DataConfig = Annotated[
    PresplitDataConfig | SingleFileDataConfig, Field(discriminator="type")
]
