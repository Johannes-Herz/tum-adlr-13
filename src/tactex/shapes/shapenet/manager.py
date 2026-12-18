import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from tqdm.auto import tqdm

from tactex import paths
from tactex.settings import get_settings
from tactex.shapes.ioop import TIMESTAMP_FORMAT, _does_seed_exist, _to_json
from tactex.shapes.mesh.mesh_to_grid import load_shape_from_obj, mesh_to_grid
from tactex.shapes.shapenet import io, splits
from tactex.shapes.shapenet.config import (
    ShapeNetCategorySplitConfig,
    ShapeNetConfig,
    ShapeNetSplitConfig,
)
from tactex.shapes.shapenet.projection import (
    CANONICAL_VIEW_AXIS,
    ViewAxis,
    project_mesh_to_grid,
    resolve_view_axis,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
AUTO_VIEW_AXIS_MAX_MESHES: int = 20


def _category_rng(seed: int, category: str) -> np.random.Generator:
    """Derive a deterministic, order-independent RNG for a ``(seed, category)`` pair."""
    digest: bytes = hashlib.sha256(f"{seed}:{category}".encode("utf-8")).digest()
    derived_seed: int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(derived_seed)


class ShapeNetManager:
    """Download, extract, split, and generate ShapeNet occupancy grid datasets.

    Wraps ``tactex.shapes.shapenet.io``, ``tactex.shapes.shapenet.splits``,
    and ``tactex.shapes.mesh.mesh_to_grid`` to produce versioned datasets under
    ``<data_root>/datasets/<category>/res<R>/v<NNN>/``:
      - ``train.npy``, ``val.npy``, ``test.npy``: bool arrays of shape ``(n_split, R, R)``
      - ``splits.json``: object-ID split, ratios, and seed used for this version
      - ``metadata.json``: generation config, seed, object counts, and array shapes
    """

    def __init__(self, config: ShapeNetConfig) -> None:
        self.config: ShapeNetConfig = config
        self.raw_dir: Path = paths.raw_dir("shapenet")
        self.extracted_dir: Path = get_settings().data_root / "extracted" / "shapenet"
        self.split_file: Path = self.extracted_dir / "splits.json"

    def _resolve_categories(self, categories: list[str] | None) -> list[str]:
        return list(self.config.categories) if categories is None else list(categories)

    def download(
        self, categories: list[str] | None = None, overwrite: bool = False
    ) -> list[Path]:
        """Download ShapeNet category archives, skipping ones already on disk."""
        cats = self._resolve_categories(categories)
        missing = [
            cat
            for cat in cats
            if overwrite or not (self.raw_dir / f"{cat}.zip").exists()
        ]
        if missing:
            io.download(categories=missing, output_dir=self.raw_dir)
        return [self.raw_dir / f"{cat}.zip" for cat in cats]

    def extract(
        self, categories: list[str] | None = None, overwrite: bool = False
    ) -> None:
        """Extract downloaded ShapeNet category archives, skipping existing folders."""
        cats = self._resolve_categories(categories)
        to_extract = [
            cat for cat in cats if overwrite or not (self.extracted_dir / cat).is_dir()
        ]
        if to_extract:
            io.extract(
                categories=to_extract,
                archive_dir=self.raw_dir,
                output_dir=self.extracted_dir,
            )

    def _load_shared_splits(self) -> dict[str, ShapeNetCategorySplitConfig]:
        if not self.split_file.exists():
            return {}
        return dict(ShapeNetSplitConfig.from_file(self.split_file).root)

    def _save_shared_splits(
        self, split_map: dict[str, ShapeNetCategorySplitConfig]
    ) -> None:
        self.extracted_dir.mkdir(parents=True, exist_ok=True)
        serialized = {cat: cfg.model_dump() for cat, cfg in sorted(split_map.items())}
        with self.split_file.open("w", encoding="utf-8") as file:
            json.dump(serialized, file, indent=2)

    def ensure_splits(
        self,
        categories: list[str] | None = None,
        overwrite: bool = False,
    ) -> dict[str, ShapeNetCategorySplitConfig]:
        """Incrementally ensure object-ID splits exist in ``extracted/shapenet/splits.json``.

        Existing categories in ``splits.json`` are preserved unless ``overwrite=True``.
        """
        cats = self._resolve_categories(categories)
        split_map = self._load_shared_splits()
        updated = False

        for cat in cats:
            if overwrite or cat not in split_map:
                raw_split = splits.split_category_ids(
                    category=cat,
                    ratios=self.config.split_ratios,
                    seed=self.config.seed,
                )
                split_map[cat] = ShapeNetCategorySplitConfig.model_validate(raw_split)
                updated = True

        if updated:
            self._save_shared_splits(split_map)
        return split_map

    def _resolve_category_split(self, category: str) -> ShapeNetCategorySplitConfig:
        """Return the shared split if ratios & seed match, otherwise compute a fresh one."""
        shared = self._load_shared_splits().get(category)
        if (
            shared is not None
            and shared.seed == self.config.seed
            and np.allclose(shared.ratios, self.config.split_ratios)
        ):
            return shared

        raw_split = splits.split_category_ids(
            category=category,
            ratios=self.config.split_ratios,
            seed=self.config.seed,
        )
        return ShapeNetCategorySplitConfig.model_validate(raw_split)

    def _mesh_path(self, category: str, obj_id: str) -> Path:
        return (
            self.extracted_dir / category / obj_id / "models" / "model_normalized.obj"
        )

    def _resolve_view_axis(
        self, category: str, object_ids: list[str]
    ) -> ViewAxis | None:
        """View axis for ``canonical`` orientation (None for ``random_3d``)."""
        if self.config.orientation != "canonical":
            return None
        if category in CANONICAL_VIEW_AXIS:
            return resolve_view_axis(category)
        meshes = [
            load_shape_from_obj(self._mesh_path(category, obj_id))
            for obj_id in object_ids[:AUTO_VIEW_AXIS_MAX_MESHES]
        ]
        return resolve_view_axis(category, meshes_for_auto=meshes)

    def _project(
        self,
        mesh: trimesh.Trimesh,
        view_axis: ViewAxis | None,
        rng: np.random.Generator,
    ) -> np.ndarray:
        cfg = self.config
        if view_axis is None:
            return mesh_to_grid(
                mesh,
                grid_size=cfg.resolution,
                scale_range=cfg.scale_range,
                padding=cfg.padding,
                rng=rng,
            )
        return project_mesh_to_grid(
            mesh,
            view_axis,
            grid_size=cfg.resolution,
            scale_range=cfg.scale_range,
            padding=cfg.padding,
            max_tilt_deg=cfg.max_tilt_deg,
            inplane_rotation_deg=cfg.inplane_rotation_deg,
            mirror=cfg.mirror,
            placement=cfg.placement,
            rng=rng,
        )

    def _rasterize_objects(
        self,
        category: str,
        object_ids: list[str],
        view_axis: ViewAxis | None,
        rng: np.random.Generator,
        desc: str,
    ) -> np.ndarray:
        """Load each object's OBJ mesh and project it ``samples_per_object`` times."""
        resolution = self.config.resolution
        if not object_ids:
            return np.empty((0, resolution, resolution), dtype=np.bool_)

        masks: list[np.ndarray] = []

        for obj_id in tqdm(object_ids, desc=desc, unit="object", leave=False):
            mesh = load_shape_from_obj(self._mesh_path(category, obj_id))
            for _ in range(self.config.samples_per_object):
                masks.append(self._project(mesh, view_axis, rng))

        return np.stack(masks, axis=0).astype(np.bool_)

    def generate(self, category: str, allow_seed_reuse: bool = False) -> Path:
        """Generate and save a versioned occupancy grid dataset for one category."""
        resolution = self.config.resolution
        seed = self.config.seed
        base_path = paths.dataset_dir(dataset=category, resolution=resolution)

        if not allow_seed_reuse and _does_seed_exist(base_path=base_path, seed=seed):
            raise ValueError(
                f"Seed {seed} was already used for category {category!r} at resolution "
                f"{resolution}. Use a new seed, or pass allow_seed_reuse=True."
            )

        category_split = self._resolve_category_split(category)

        # Optionally cap object count per split while keeping ratios intact.
        selected_ids: dict[str, list[str]] = {}
        for split_name in SPLIT_NAMES:
            ids = list(category_split[split_name])
            if self.config.max_objects is not None:
                ratio_idx = SPLIT_NAMES.index(split_name)
                cap = max(
                    1,
                    int(self.config.max_objects * self.config.split_ratios[ratio_idx]),
                )
                ids = ids[:cap]
            selected_ids[split_name] = ids

        view_axis = self._resolve_view_axis(category, selected_ids["train"])

        rng = _category_rng(seed=seed, category=category)
        split_arrays: dict[str, np.ndarray] = {}
        for split_name in SPLIT_NAMES:
            split_arrays[split_name] = self._rasterize_objects(
                category=category,
                object_ids=selected_ids[split_name],
                view_axis=view_axis,
                rng=rng,
                desc=f"{category} [{split_name}]",
            )

        versioned_path = paths.new_versioned_dir(base_path=base_path)

        split_arrays_metadata: dict[str, dict[str, Any]] = {}
        for split_name in SPLIT_NAMES:
            arr = split_arrays[split_name]
            np.save(versioned_path / f"{split_name}.npy", arr)
            split_arrays_metadata[split_name] = {
                "dtype": "bool",
                "shape": list(arr.shape),
            }

        version_split = ShapeNetCategorySplitConfig(
            ratios=category_split.ratios,
            seed=category_split.seed,
            train=selected_ids["train"],
            val=selected_ids["val"],
            test=selected_ids["test"],
        )
        with (versioned_path / "splits.json").open("w", encoding="utf-8") as file:
            json.dump(version_split.model_dump(), file, indent=2)

        metadata: dict[str, Any] = {
            "category": category,
            "version": versioned_path.name,
            "resolution": resolution,
            "seed": seed,
            "samples_per_object": self.config.samples_per_object,
            "orientation": self.config.orientation,
            "view_axis": view_axis,
            "split_ratios": list(self.config.split_ratios),
            "object_counts": {s: len(selected_ids[s]) for s in SPLIT_NAMES},
            "split_counts": {s: int(split_arrays[s].shape[0]) for s in SPLIT_NAMES},
            "config": self.config.model_dump(),
            "arrays": split_arrays_metadata,
            "created": datetime.now(tz=UTC).strftime(TIMESTAMP_FORMAT),
        }
        with (versioned_path / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, default=_to_json)

        return versioned_path

    def run(
        self,
        download: bool = True,
        extract: bool = True,
        allow_seed_reuse: bool = False,
    ) -> dict[str, Path]:
        """Run the full pipeline for all configured categories and return versioned paths."""
        if download:
            self.download()
        if extract:
            self.extract()
        self.ensure_splits()

        saved_paths: dict[str, Path] = {}
        for category in tqdm(
            self.config.categories, desc="Generating ShapeNet categories", leave=True
        ):
            saved_paths[category] = self.generate(
                category=category, allow_seed_reuse=allow_seed_reuse
            )
        return saved_paths
