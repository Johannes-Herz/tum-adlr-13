from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, field_validator, model_validator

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
    center: tuple[float, float] | None = None
    """Fixed bounding-box center for every shape, e.g. (0, 0). None places shapes randomly.

    (0, 0) always fits; other points may cut off shapes at the grid edge.
    For arcs this is the circle center, so open arcs sit slightly off their bounding-box center.
    """


class CircleConfig(BasePrimitiveConfig):
    primitive: Literal["circle"] = "circle"
    min_radius: float = 0.1
    max_radius: float = 1.0


class RectangleConfig(BasePrimitiveConfig):
    primitive: Literal["rectangle"] = "rectangle"
    min_size: float = 0.1
    max_size: float = 2.0
    min_angle: float = 0.0
    max_angle: float = float(np.pi / 2)


class TriangleConfig(BasePrimitiveConfig):
    primitive: Literal["triangle"] = "triangle"
    min_area: float = 0.05
    max_area: float = 2.0
    min_height: float = 0.15
    max_height: float = 2.0


class PolygonConfig(BasePrimitiveConfig):
    """Random star-shaped (possibly non-convex) polygons with straight edges.

    Vertices are placed at roughly evenly spaced angles around the center.
    Each vertex radius is `radius * U(1 - concavity, 1)`, so `concavity = 0`
    gives convex (cyclic) polygons and larger values give deeper dents.
    """

    primitive: Literal["polygon"] = "polygon"
    min_vertices: int = 4
    max_vertices: int = 10
    min_radius: float = 0.3
    max_radius: float = 1.0
    min_concavity: float = 0.0
    max_concavity: float = 0.6
    angle_jitter: float = 0.8
    """Fraction of the even angular spacing by which vertex angles may deviate."""


class CapsuleConfig(BasePrimitiveConfig):
    """Capsules (stadiums): thick line segments with round ends."""

    primitive: Literal["capsule"] = "capsule"
    min_length: float = 0.0
    """Length of the straight segment (excluding the round caps)."""
    max_length: float = 1.6
    min_radius: float = 0.05
    max_radius: float = 0.4
    min_angle: float = 0.0
    max_angle: float = float(np.pi)


class BlobConfig(BasePrimitiveConfig):
    """Smooth star-shaped blobs with radius r(t) = r0 * (1 + sum_k a_k cos(k t + phi_k)).

    Harmonics k = 2..max_harmonic are used with amplitudes ~ N(0, 1) / k^decay,
    rescaled so that sum_k |a_k| equals the sampled irregularity (< 1 keeps
    the radius positive).
    """

    primitive: Literal["blob"] = "blob"
    num_points: int = 128
    min_radius: float = 0.3
    max_radius: float = 0.8
    max_harmonic: int = 6
    decay: float = 1.0
    min_irregularity: float = 0.1
    max_irregularity: float = 0.6

    @field_validator("max_irregularity")
    @classmethod
    def _validate_irregularity(cls, value: float) -> float:
        if not 0.0 <= value < 1.0:
            raise ValueError(f"max_irregularity must be in [0, 1), got {value}")
        return value


class EllipseConfig(BasePrimitiveConfig):
    primitive: Literal["ellipse"] = "ellipse"
    min_semi_axis: float = 0.1
    max_semi_axis: float = 1.0
    min_angle: float = 0.0
    max_angle: float = float(np.pi)


class ArcConfig(BasePrimitiveConfig):
    """Thick circular arcs with round caps; closed rings (annuli) with `ring_probability`."""

    primitive: Literal["arc"] = "arc"
    min_radius: float = 0.2
    max_radius: float = 0.9
    min_thickness: float = 0.05
    """Full width of the arc band."""
    max_thickness: float = 0.3
    min_aperture: float = float(np.pi / 3)
    """Covered angle in radians; 2*pi is a closed ring."""
    max_aperture: float = float(2 * np.pi)
    ring_probability: float = 0.2


type PrimitiveConfig = Annotated[
    CircleConfig
    | RectangleConfig
    | TriangleConfig
    | PolygonConfig
    | CapsuleConfig
    | BlobConfig
    | EllipseConfig
    | ArcConfig,
    Field(discriminator="primitive"),
]

PRIMITIVE_CONFIGS_REGISTRY: dict[str, type[PrimitiveConfig]] = {
    "circle": CircleConfig,
    "rectangle": RectangleConfig,
    "triangle": TriangleConfig,
    "polygon": PolygonConfig,
    "capsule": CapsuleConfig,
    "blob": BlobConfig,
    "ellipse": EllipseConfig,
    "arc": ArcConfig,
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

    @model_validator(mode="after")
    def _validate_centers(self) -> Self:
        low, high = self.grid_config.min_coord, self.grid_config.max_coord
        for config in self.primitive_configs:
            if config.center is not None and not all(
                low <= c <= high for c in config.center
            ):
                raise ValueError(
                    f"center {config.center} of {config.primitive!r} lies outside the grid "
                    f"[{low}, {high}]"
                )
        return self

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
