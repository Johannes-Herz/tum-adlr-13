import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from tactex import timings
from tactex.sensing.raycasting import cast, sample, traverse
from tactex.sensing.raycasting_optimized import sample_and_cast_dda
from tactex.timings import TimedDataLoader, timed
from tactex.typing import OccupancyGrid2D, Ray2D, Traversal2D, TraversalGrid2D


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


def _random_flip_rot90(grid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply one of the 8 lossless square symmetries (mirror and 90 degree rotations)."""
    if rng.random() < 0.5:
        grid = np.fliplr(grid)
    return np.rot90(grid, k=rng.integers(4))


class OptimizedTactileCollate:
    """Turns a batch of full occupancy grids into (observation, target).

    A share of `few_rays_share` of the shapes gets 0 to `few_rays` rays, the others get
    `few_rays + 1` to `max_rays` (all bounds inclusive).
    """

    def __init__(
        self,
        resolution: int,
        max_rays: int,
        seed: int,
        per_process: bool = True,
        augment: bool = False,
        few_rays: int = 20,
        few_rays_share: float = 0.75,
        random_fraction: float = 0.2,
    ):
        if few_rays >= max_rays:
            raise ValueError(
                f"few_rays ({few_rays}) must be smaller than max_rays ({max_rays})."
            )
        self.resolution: int = resolution
        self.max_rays: int = max_rays
        self.seed: int = seed
        self.per_process: bool = per_process
        self.augment: bool = augment
        self.few_rays: int = few_rays
        self.few_rays_share: float = few_rays_share
        self.random_fraction: float = random_fraction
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

    def _sample_num_rays(self, b: int, rng: np.random.Generator) -> np.ndarray:
        few = rng.integers(0, self.few_rays, size=(b, 1), endpoint=True)
        many = rng.integers(
            self.few_rays + 1, self.max_rays, size=(b, 1), endpoint=True
        )
        return np.where(rng.random((b, 1)) < self.few_rays_share, few, many)

    @timed()
    def __call__(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        rng = self._get_rng()

        if isinstance(batch[0], (tuple, list)):
            batch = [b[0] for b in batch]
        if self.augment:  # before ray casting, so rays and target match
            batch = [_random_flip_rot90(grid, rng) for grid in batch]
        batch: OccupancyGrid2D = np.stack(batch, axis=0)
        B, _, _ = batch.shape
        num_rays: np.ndarray = self._sample_num_rays(B, rng)
        traversal_grids: TraversalGrid2D = sample_and_cast_dda(
            occupancy_grids=batch,
            num_rays=num_rays,
            rng=rng,
            random_fraction=self.random_fraction,
        )
        x = torch.from_numpy(traversal_grids).bool()  # (B, 3, H, W)
        y = torch.from_numpy(batch[:, None]).bool()  # (B, 1, H, W)
        return x, y


def build_dataloader(
    dataset: ConcatDataset,
    batch_size: int,
    shuffle: bool,
    resolution: int,
    max_rays: int,
    name: str,
    seed: int,
    num_workers: int = 0,
    optimized: bool = False,
    per_process: bool = False,
    augment: bool = False,
    few_rays: int = 20,
    few_rays_share: float = 0.75,
    random_fraction: float = 0.2,
) -> DataLoader:
    """Build a dataloader that casts random rays onto each batch of shapes.

    `few_rays`, `few_rays_share` and `random_fraction` only apply if `optimized=True`.
    """
    if augment and not optimized:
        raise ValueError("augment=True needs optimized=True.")
    collate_fn = (
        OptimizedTactileCollate(
            resolution=resolution,
            max_rays=max_rays,
            seed=seed,
            per_process=per_process,
            augment=augment,
            few_rays=few_rays,
            few_rays_share=few_rays_share,
            random_fraction=random_fraction,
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
