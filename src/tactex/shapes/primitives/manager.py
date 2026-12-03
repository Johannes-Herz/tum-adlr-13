import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from tactex import paths
from tactex.shapes.ioop import TIMESTAMP_FORMAT, _does_seed_exist, _to_json
from tactex.shapes.primitives import generation, sampling, sdfs
from tactex.shapes.primitives.config import (
    GenerationConfig,
    GridConfig,
    PrimitiveConfig,
    SplitConfig,
)
from tactex.typing import (
    OccupancyGrid2D,
    SDFGrid2D,
    SignedDistanceFunctionBuilder,
)


@dataclass
class PrimitiveGenerationResult:
    """In-memory output of generating one primitive type."""

    primitive_config: PrimitiveConfig
    seed: int
    occupancy_grids: OccupancyGrid2D
    sdf_grids: SDFGrid2D | None
    sample_params: sampling.SampleParams
    split: SplitConfig


def _primitive_rng(seed: int, primitive_name: str) -> np.random.Generator:
    """Derive a deterministic, order-independent RNG for a `(seed, primitive)` pair."""
    digest: bytes = hashlib.sha256(f"{seed}:{primitive_name}".encode("utf-8")).digest()
    derived_seed: int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(derived_seed)


class PrimitiveManager:
    """Generate, split, and save primitive occupancy grids under `data/generated/`.

    Each saved primitive version has the layout:
    `<data_root>/generated/<primitive>/res<R>/v<NNN>/`:
      - `train.npy`, `val.npy`, `test.npy`: bool arrays of shape `(n_split, R, R)`
      - `splits.json`: `ratios`, `seed`, and `train`/`val`/`test` index lists
      - `metadata.json`: generation config, seed, split counts, and array shapes
    """

    def __init__(self, generation_config: GenerationConfig) -> None:
        self.generation_config: GenerationConfig = generation_config
        self.grid_config: GridConfig = generation_config.grid_config
        self.primitive_configs: list[PrimitiveConfig] = (
            generation_config.primitive_configs
        )
        self.sdf_builders: dict[str, SignedDistanceFunctionBuilder] = {
            cfg.primitive: sdfs.REGISTRY[cfg.primitive]
            for cfg in self.primitive_configs
        }
        self.sample_fns: dict[str, sampling.SampleFunction] = {
            cfg.primitive: sampling.REGISTRY[cfg.primitive]
            for cfg in self.primitive_configs
        }

    @staticmethod
    def split_indices(
        num_samples: int,
        ratios: tuple[float, float, float],
        seed: int,
    ) -> SplitConfig:
        """Deterministically partition `0..num_samples-1` into train/val/test indices."""
        if not np.isclose(sum(ratios), 1.0):
            raise ValueError(f"Ratios must sum to 1.0, got {ratios}")

        rng: np.random.Generator = np.random.default_rng(seed=seed)
        indices: list[int] = rng.permutation(num_samples).tolist()
        n_train: int = int(num_samples * ratios[0])
        n_val: int = int(num_samples * ratios[1])

        return SplitConfig(
            ratios=ratios,
            seed=seed,
            train=indices[:n_train],
            val=indices[n_train : n_train + n_val],
            test=indices[n_train + n_val :],
        )

    def generate(self, primitive_config: PrimitiveConfig) -> PrimitiveGenerationResult:
        """Generate grids and train/val/test split for a single primitive."""
        name: str = primitive_config.primitive
        effective_seed: int = (
            primitive_config.seed
            if primitive_config.seed is not None
            else self.generation_config.seed
        )
        rng: np.random.Generator = _primitive_rng(
            seed=effective_seed, primitive_name=name
        )
        occupancy_grids, sdf_grids, sample_params = generation.generate(
            primitive_config=primitive_config,
            grid_config=self.grid_config,
            sdf_builder=self.sdf_builders[name],
            sample_fn=self.sample_fns[name],
            rng=rng,
        )
        split: SplitConfig = self.split_indices(
            num_samples=occupancy_grids.shape[0],
            ratios=self.generation_config.split_ratios,
            seed=effective_seed,
        )
        return PrimitiveGenerationResult(
            primitive_config=primitive_config,
            seed=effective_seed,
            occupancy_grids=occupancy_grids,
            sdf_grids=sdf_grids,
            sample_params=sample_params,
            split=split,
        )

    def save(
        self,
        result: PrimitiveGenerationResult,
        allow_seed_reuse: bool = False,
    ) -> Path:
        """Save one generated primitive as a new immutable version with train/val/test splits."""
        generator: str = result.primitive_config.primitive
        resolution: int = self.grid_config.resolution
        seed: int = result.seed
        occupancy_grids: np.ndarray = result.occupancy_grids.astype(bool)

        n_samples: int = occupancy_grids.shape[0]
        expected_shape: tuple[int, int, int] = (n_samples, resolution, resolution)
        if occupancy_grids.shape != expected_shape:
            raise ValueError(
                f"occupancy_grids has shape {occupancy_grids.shape}. Expected {expected_shape}."
            )

        base_path: Path = paths.generator_dir(
            generator=generator, resolution=resolution
        )
        if not allow_seed_reuse and _does_seed_exist(base_path=base_path, seed=seed):
            raise ValueError(
                f"Seed {seed} was already used for generator {generator!r} at resolution "
                f"{resolution}. Use a new seed, or pass allow_seed_reuse=True."
            )

        versioned_path: Path = paths.new_versioned_dir(base_path=base_path)

        split_arrays_metadata: dict[str, dict[str, Any]] = {}
        for split_name in ("train", "val", "test"):
            split_grids: np.ndarray = occupancy_grids[result.split[split_name]]
            np.save(versioned_path / f"{split_name}.npy", split_grids)
            split_arrays_metadata[split_name] = {
                "dtype": "bool",
                "shape": list(split_grids.shape),
            }

        with (versioned_path / "splits.json").open("w", encoding="utf-8") as file:
            json.dump(result.split.model_dump(), file, indent=2)

        metadata: dict[str, Any] = {
            "generator": generator,
            "version": versioned_path.name,
            "resolution": resolution,
            "seed": seed,
            "number_of_samples": n_samples,
            "split_ratios": list(result.split.ratios),
            "split_counts": {
                "train": len(result.split.train),
                "val": len(result.split.val),
                "test": len(result.split.test),
            },
            "grid_config": self.grid_config.model_dump(),
            "generator_params": result.primitive_config.model_dump(),
            "arrays": split_arrays_metadata,
            "created": datetime.now(tz=UTC).strftime(TIMESTAMP_FORMAT),
        }
        with (versioned_path / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, default=_to_json)

        return versioned_path

    def run(self, allow_seed_reuse: bool = False) -> dict[str, Path]:
        """Generate and save configured primitives one at a time, returning their versioned paths."""
        saved_paths: dict[str, Path] = {}
        for primitive_config in tqdm(
            self.primitive_configs, leave=True, desc="Generating primitives"
        ):
            result: PrimitiveGenerationResult = self.generate(
                primitive_config=primitive_config
            )
            saved_paths[primitive_config.primitive] = self.save(
                result=result, allow_seed_reuse=allow_seed_reuse
            )
        return saved_paths
