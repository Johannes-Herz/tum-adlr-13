from typing import Literal

from pydantic import ConfigDict, Field, RootModel, field_validator

from tactex.configs import FileConfig


class ShapeNetCategorySplitConfig(FileConfig):
    """Configuration for ShapeNet dataset splits."""

    ratios: tuple[float, float, float]
    seed: int
    train: list[str]
    val: list[str]
    test: list[str]

    def __getitem__(self, split: str) -> list[str]:
        if split == "train":
            return self.train
        elif split == "val":
            return self.val
        elif split == "test":
            return self.test
        else:
            raise ValueError(f"Invalid split: {split}")


class ShapeNetSplitConfig(
    RootModel[dict[str, ShapeNetCategorySplitConfig]], FileConfig
):
    """Configuration for ShapeNet dataset splits for all categories."""

    # RootModel forbids setting `extra`, so undo FileConfig's extra="forbid".
    model_config = ConfigDict(arbitrary_types_allowed=True, extra=None)

    def __getitem__(self, key: str) -> ShapeNetCategorySplitConfig:
        return self.root[key]

    def __iter__(self):
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)


class ShapeNetConfig(FileConfig):
    """Configuration for downloading, extracting, splitting, and rasterizing ShapeNet categories."""

    categories: list[str] = Field(min_length=1)
    resolution: int = Field(default=64, ge=32)
    samples_per_object: int = Field(default=5, gt=0)
    scale_range: tuple[float, float] = Field(default=(0.6, 1.0))
    padding: int = Field(default=2, ge=0)
    max_objects: int | None = Field(default=None, gt=0)
    split_ratios: tuple[float, float, float] = Field(default=(0.8, 0.1, 0.1))
    seed: int = Field(default=42, ge=0)
    # "canonical": per-category view axis (see projection.CANONICAL_VIEW_AXIS) + optional tilt
    # + 2D rotation/mirror. "random_3d": legacy uniform SO(3) rotation via mesh_to_grid.
    orientation: Literal["canonical", "random_3d"] = "canonical"
    max_tilt_deg: float = Field(default=0.0, ge=0, lt=15)  # 0 = no 3D tilt
    inplane_rotation_deg: float = Field(default=180.0, ge=0, le=180)
    mirror: bool = True
    # "center": bounding box centered in the grid. "random": shifted to a random position where
    # the shape still fits (like the primitives). Only used with orientation="canonical".
    placement: Literal["center", "random"] = "center"

    @field_validator("split_ratios")
    @classmethod
    def _validate_split_ratios(
        cls, ratios: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        if any(r < 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError(
                f"split_ratios must be non-negative and sum to 1.0, got {ratios}"
            )
        return ratios

    @field_validator("scale_range")
    @classmethod
    def _validate_scale_range(
        cls, scale_range: tuple[float, float]
    ) -> tuple[float, float]:
        low, high = scale_range
        if low <= 0 or high <= 0 or low > high:
            raise ValueError(
                f"scale_range must satisfy 0 < low <= high, got {scale_range}"
            )
        return scale_range
