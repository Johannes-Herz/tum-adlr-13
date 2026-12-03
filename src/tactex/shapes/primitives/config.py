from typing import Annotated, Literal

import numpy as np
from pydantic import Field, field_validator

from tactex.configs import FileConfig


class GridConfig(FileConfig):
    resolution: int = 64
    min_coord: float = -1.0
    max_coord: float = 1.0

    @property
    def span(self) -> float:
        return self.max_coord - self.min_coord


class BasePrimitiveConfig(FileConfig):
    primitive: str
    num_samples: int
    seed: int | None = None
    max_retries: int = 25


class CircleConfig(BasePrimitiveConfig):
    primitive: Literal["circle"] = "circle"
    min_radius: float = 0.0
    max_radius: float = 1.0


class RectangleConfig(BasePrimitiveConfig):
    primitive: Literal["rectangle"] = "rectangle"
    min_size: float = 0.0
    max_size: float = 2.0
    min_angle: float = 0.0
    max_angle: float = float(np.pi / 2)


class TriangleConfig(BasePrimitiveConfig):
    primitive: Literal["triangle"] = "triangle"
    min_area: float = 0.0
    max_area: float = 2.0
    min_height: float = 0.0
    max_height: float = 2.0


type PrimitiveConfig = Annotated[
    CircleConfig | RectangleConfig | TriangleConfig,
    Field(discriminator="primitive"),
]

PRIMITIVE_CONFIGS_REGISTRY: dict[str, type[PrimitiveConfig]] = {
    "circle": CircleConfig,
    "rectangle": RectangleConfig,
    "triangle": TriangleConfig,
}


class SplitConfig(FileConfig):
    ratios: tuple[float, float, float]
    seed: int
    train: list[int]
    val: list[int]
    test: list[int]

    def __getitem__(self, split: str) -> list[int]:
        if split == "train":
            return self.train
        elif split == "val":
            return self.val
        elif split == "test":
            return self.test
        else:
            raise ValueError(f"Invalid split: {split!r}")


class GenerationConfig(FileConfig):
    seed: int = 42
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    grid_config: GridConfig = GridConfig()
    primitive_configs: list[PrimitiveConfig]

    @field_validator("split_ratios")
    @classmethod
    def _validate_split_ratios(
        cls, ratios: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(r < 0.0 for r in ratios) or not np.isclose(sum(ratios), 1.0):
            raise ValueError(
                f"split_ratios must be non-negative and sum to 1.0, got {ratios}"
            )
        return ratios
