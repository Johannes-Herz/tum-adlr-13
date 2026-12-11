from pathlib import Path
from typing import Literal

import numpy as np
from torch.utils.data import ConcatDataset, Dataset

from tactex.configs.data import DataConfig
from tactex.paths import dataset_dir, versioned_dir
from tactex.timings import timed


class OccupancyGridDatasetV2(Dataset):
    @timed()
    def __init__(
        self,
        dataset: str,
        resolution: int,
        version: int,
        split: Literal["train", "val", "test"],
        in_memory: bool = False,
        limit: int | None = None,
        seed: int = 0,
    ):
        self.dataset: str = dataset
        self.resolution: int = resolution
        self.version: int = version
        self.split: Literal["train", "val", "test"] = split
        self.in_memory: bool = in_memory
        self.limit: int | None = limit
        self.seed: int = seed
        self.mmap_mode: Literal["r"] | None = None if in_memory else "r"
        self.grids: np.ndarray | None = None
        self.filepath: Path = self._build_filepath()
        self.grids = np.load(self.filepath, mmap_mode=self.mmap_mode)
        self.indices: np.ndarray = self._build_indices()

    def _build_filepath(self) -> Path:
        base_path: Path = dataset_dir(self.dataset, self.resolution)
        versioned_path: Path = versioned_dir(base_path, self.version)
        filepath: Path = versioned_path / f"{self.split}.npy"
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        return filepath

    def _build_indices(self) -> np.ndarray:
        rng: np.random.Generator = np.random.default_rng(0)
        indices: np.ndarray = rng.permutation(len(self.grids))
        if self.limit is not None:
            indices = indices[: self.limit]
        return indices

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


def build_dataset(
    config: DataConfig, split: Literal["train", "val", "test"]
) -> ConcatDataset:
    """Build a concatenated dataset from the provided configuration."""
    datasets: list[OccupancyGridDatasetV2] = []
    for ref in config.datasets:
        dataset = OccupancyGridDatasetV2(
            dataset=ref.name,
            resolution=config.resolution,
            version=ref.version,
            split=split,
            in_memory=config.in_memory,
            limit=getattr(ref.limits, split),
        )
        datasets.append(dataset)
    return ConcatDataset(datasets)
