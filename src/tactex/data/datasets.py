from pathlib import Path
from typing import Literal

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

from tactex.configs.data import DataConfig, PresplitDataConfig, SingleFileDataConfig
from tactex.data.split import load_split_indices
from tactex.paths import category_dir, dataset_dir, res_dir, versioned_dir
from tactex.settings import get_settings
from tactex.timings import timed


class OccupancyGridDatasetV2(Dataset):
    @timed()
    def __init__(
        self,
        filepath: Path,
        rows: np.ndarray | None = None,
        in_memory: bool = True,
        limit: int | None = None,
        seed: int = 0,
    ):
        self.filepath: Path = filepath
        self.in_memory: bool = in_memory
        self.limit: int | None = limit
        self.seed: int = seed
        self.mmap_mode: Literal["r"] | None = None if in_memory else "r"
        self.grids: np.ndarray = np.load(self.filepath, mmap_mode=self.mmap_mode)
        rows = (
            np.arange(len(self.grids))
            if rows is None
            else np.asarray(rows, dtype=np.int64)
        )
        rows = np.random.default_rng(seed).permutation(rows)
        self.indices: np.ndarray = rows if limit is None else rows[:limit]

    def __getitem__(self, index: int) -> np.ndarray:
        return np.array(self.grids[self.indices[index]], dtype=bool)

    def __len__(self) -> int:
        return len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["grids"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.grids = np.load(self.filepath, mmap_mode=self.mmap_mode)


def build_presplit_dataset(
    config: PresplitDataConfig, split: Literal["train", "val", "test"]
) -> ConcatDataset:
    """Build a concatenated dataset from the provided configuration."""
    datasets: list[OccupancyGridDatasetV2] = []
    for ref in config.datasets:
        dataset = OccupancyGridDatasetV2(
            filepath=versioned_dir(
                dataset_dir(ref.name, config.resolution), ref.version
            )
            / f"{split}.npy",
            in_memory=config.in_memory,
            limit=getattr(ref.limits, split),
        )
        datasets.append(dataset)
    return ConcatDataset(datasets)


def build_single_file_dataset(
    config: SingleFileDataConfig, split: Literal["train", "val", "test"]
) -> ConcatDataset:
    """Build a single-file dataset from the provided configuration."""

    def _split_file(config: SingleFileDataConfig, grid_dir: Path, name: str) -> Path:
        if config.split_dir is None:
            return (
                grid_dir / "split_indices.npz"
            )  # the data's own split (target layout)
        split_dir: Path = (
            config.split_dir
            if config.split_dir.is_absolute()
            else get_settings().models_root / config.split_dir
        )
        return (
            split_dir / name / "split_indices.npz"
        )  # legacy: split saved next to a reconstructor

    datasets: list[OccupancyGridDatasetV2] = []
    for name in config.names:
        grid_dir: Path = versioned_dir(
            res_dir(
                category_dir(config.source, name, full_grid=True), config.resolution
            ),
            config.version,
        )
        rows: np.ndarray = load_split_indices(_split_file(config, grid_dir, name))[
            split
        ]
        datasets.append(
            OccupancyGridDatasetV2(
                filepath=grid_dir / "occupancy_grid.npy",
                rows=rows,
                in_memory=config.in_memory,
                limit=getattr(config.limits, split),
            )
        )
    return ConcatDataset(datasets)


def build_dataset(
    config: DataConfig, split: Literal["train", "val", "test"]
) -> ConcatDataset:
    if isinstance(config, PresplitDataConfig):
        return build_presplit_dataset(config, split)
    if isinstance(config, SingleFileDataConfig):
        return build_single_file_dataset(config, split)
    raise ValueError(f"Unsupported data config type: {type(config)}")
