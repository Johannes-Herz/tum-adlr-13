from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from tactex import timings
from tactex.sensing.raycasting import cast, sample, traverse
from tactex.sensing.raycasting_optimized import sample_and_cast_dda
from tactex.timings import TimedDataLoader, timed
from tactex.typing import OccupancyGrid2D, Ray2D, Traversal2D, TraversalGrid2D


class OccupancyGridDataset(Dataset):
    """Loads occupancy grids from disk.
    Expected layout in `root`:
        grids.npy   (N, D, H, W)  uint8/bool

    When using filename, since entire dataset is in one file, e.g. occupancy_grids.npy, be careful usinf "in_memory=True",
    as it each split will load the enitre dataset into memory.
    """

    @timed()
    def __init__(
        self,
        root: Path,
        split: Literal["train", "val", "test"],
        in_memory: bool = False,
        limit: int | None = None,
        filename: str | None = None,
        indices: np.ndarray | None = None,
    ):
        self.root: Path = root
        self.split: Literal["train", "val", "test"] = split
        self.in_memory: bool = in_memory
        self.mmap_mode: Literal["r"] | None = None if in_memory else "r"
        self.grids: np.ndarray | np.memmap | None = None
        self.limit: int | None = limit

        self.filenmae = f"{filename}.npy" if filename else f"{self.split}.npy"
        self.indices = (
            np.asarray(indices, dtype=np.int64) if indices is not None else None
        )

        self._combined: ConcatDataset | None = None

    @classmethod
    def concatenate(
        cls, datasets: list["OccupancyGridDataset"]
    ) -> "OccupancyGridDataset":
        """Concatenate multiple OccupancyGridDataset instances into one."""
        if not datasets:
            raise ValueError("At least one dataset is required.")

        first = datasets[0]
        if len(datasets) == 1:
            return first

        combined = cls(root=first.root, split=first.split)
        combined._combined = ConcatDataset(datasets)
        return combined

    def _lazy_load(self) -> np.ndarray | np.memmap:
        if self.grids is None:
            self.grids = np.load(self.root / self.filenmae, mmap_mode=self.mmap_mode)
        return self.grids

    def __getitem__(self, index: int) -> np.ndarray:
        if self._combined is not None:
            if isinstance(index, np.ndarray):
                return np.stack([self._combined[int(i)] for i in index])
            return self._combined[index]

        if self.grids is None:
            self._lazy_load()

        if self.indices is not None:
            index = self.indices[index]

        return np.array(self.grids[index]).astype(np.bool)

    def __len__(self):
        if self._combined is not None:
            return len(self._combined)

        if self.grids is None:
            self._lazy_load()

        if self.indices is not None:
            length = len(self.indices)
        else:
            length = self.grids.shape[0]

        return min(self.limit, length) if self.limit is not None else length


class TactileCollate:
    """Turns a batch of full occupancy grids into (observation, target)."""

    def __init__(self, resolution: int, max_rays: int, seed: int | None = None):
        self.resolution: int = resolution
        self.max_rays: int = max_rays
        self.seed: int | None = seed
        self.rng: np.random.Generator = np.random.default_rng(seed=seed)

    @timed()
    def __call__(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch[0], (tuple, list)):
            batch = [b[0] for b in batch]
        batch: OccupancyGrid2D = np.stack(batch, axis=0)
        B, _, _ = batch.shape
        num_rays: np.ndarray = self.rng.integers(low=1, high=self.max_rays, size=(B, 1))
        max_rays_for_batch: int = int(np.max(num_rays))
        rays: Ray2D = sample(
            resolution=self.resolution,
            b=B,
            n=max_rays_for_batch,  # Sample no. of rays per grid before and limit ray generation here to minimize memory
            rng=self.rng,
        )
        traversals: Traversal2D = traverse(rays=rays, resolution=self.resolution)
        traversal_grids: TraversalGrid2D = cast(
            occupancy_grids=batch, traversals=traversals, num_rays=num_rays
        )
        x = torch.from_numpy(traversal_grids).bool()  # (B, 3, H, W)
        y = torch.from_numpy(batch[:, None]).bool()  # (B, 1, H, W)
        return x, y


class OptimizedTactileCollate:
    def __init__(
        self, resolution: int, max_rays: int, seed: int, per_process: bool = True
    ):
        self.resolution: int = resolution
        self.max_rays: int = max_rays
        self.seed: int = seed
        self.per_process: bool = per_process
        self._rng: np.random.Generator | None = None
        self._rng_key: int | None = None

    def _get_rng(self) -> np.random.Generator:
        if not self.per_process:
            if self._rng is None:
                self._rng = np.random.default_rng(self.seed)
            return self._rng
        key = torch.initial_seed()
        if key != self._rng_key:
            self._rng = np.random.default_rng([self.seed, key % 2**32])
            self._rng_key = key
        return self._rng

    @timed()
    def __call__(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self._get_rng()

        if isinstance(batch[0], (tuple, list)):
            batch = [b[0] for b in batch]
        batch: OccupancyGrid2D = np.stack(batch, axis=0)
        B, _, _ = batch.shape
        num_rays: np.ndarray = rng.integers(low=1, high=self.max_rays, size=(B, 1))
        traversal_grids: TraversalGrid2D = sample_and_cast_dda(
            occupancy_grids=batch, num_rays=num_rays, rng=rng
        )
        x = torch.from_numpy(traversal_grids).bool()  # (B, 3, H, W)
        y = torch.from_numpy(batch[:, None]).bool()  # (B, 1, H, W)
        return x, y


def build_dataloader(
    dataset: OccupancyGridDataset,
    batch_size: int,
    shuffle: bool,
    resolution: int,
    max_rays: int,
    name: str,
    seed: int,
    num_workers: int = 0,
    optimized: bool = False,
    per_process: bool = False,
) -> DataLoader:
    collate_fn = (
        OptimizedTactileCollate(
            resolution=resolution, max_rays=max_rays, seed=seed, per_process=per_process
        )
        if optimized
        else TactileCollate(resolution=resolution, max_rays=max_rays, seed=seed)
    )
    common: dict = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 4 if num_workers > 0 else None,
    }
    if timings.is_enabled():
        return TimedDataLoader(
            dataset,
            name=name,
            collate_fn=collate_fn,
            **common,
        )
    return DataLoader(dataset, collate_fn=collate_fn, **common)
