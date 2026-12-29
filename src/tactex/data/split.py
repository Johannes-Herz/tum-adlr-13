"""Split and helper functions to load dataset for train, validation, and test, from a single
occupancy grid dataset, based on split indices saved during reconstrcution network training."""

import json
from pathlib import Path

import numpy as np

# from tactex.data.datasets import OccupancyGridDataset
from tactex.paths import category_dir, res_dir, versioned_dir


def split_indices(
    grid_count: int,
    samples_per_object: int,
    num_objects: int,
    val_fraction: float,
    test_fraction: float,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Splits datset in test, validation, and train according to their objects.

    Returns a dict with train, val, and test and each entry has a 1D array containing the indices of the grids,
    which will be in the split.
    """
    if samples_per_object < 1 or grid_count % samples_per_object != 0:
        raise ValueError("Grid count must be devisible by samples per object.")
    if not (0 < val_fraction < 1 and 0 <= test_fraction < 1 - val_fraction):
        raise ValueError("Require val > 0, test >= 0 and val + test < 1.")
    if grid_count != samples_per_object * num_objects:
        raise ValueError(
            "Number of objects does not match grid count and samples per object."
        )

    objects = np.random.default_rng(seed).permutation(num_objects)

    n_val = int(len(objects) * val_fraction)
    n_test = int(len(objects) * test_fraction)
    n_train = len(objects) - n_val - n_test

    if n_val == 0 or (test_fraction > 0 and n_test == 0) or n_train == 0:
        raise ValueError("Too few objects for nonempty train/validation/test splits.")

    object_splits = {
        "train": objects[:n_train],
        "val": objects[n_train : n_train + n_val],
        "test": objects[n_train + n_val :],
    }

    grid_splits = {
        split_name: (
            object_ids[:, None] * samples_per_object + np.arange(samples_per_object)
        ).reshape(-1)
        for split_name, object_ids in object_splits.items()
    }

    return grid_splits


def save_split_indices(dir: Path, grid_splits: dict) -> None:
    dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dir / "split_indices.npz", **grid_splits)


def get_split_path(model_path: Path, category: str) -> Path:
    """
    Args:
        model_path: Path to the trained reconstruction model checkpoint.
            Expects best model: .../checkpoints_<run_id>/best.pt
        category: The category of the dataset.
    Returns:
        Path to the split indices file for the given category.
    """
    split_path = model_path.parent.parent / "splits" / category / "split_indices.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Split indices file not found: {split_path}.")
    return split_path


def load_split_indices(split_path: Path) -> dict[str, np.ndarray]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Split indices file not found: {split_path}")

    with np.load(split_path, allow_pickle=False) as saved_splits:
        return {name: saved_splits[name] for name in ("train", "val", "test")}


def get_dataset_path(config: dict) -> tuple[Path, dict]:
    """
    Args:
        config: Dictionary containg dataset configurations.
            Expects single a single category under "category"
    Returns:
        Path to the dataset and its metadata.
    """
    input_dir = category_dir(
        config["source"], config["category"], full_grid=True, extracted=False
    )
    input_dir = res_dir(input_dir, config["resolution"])
    input_dir = versioned_dir(
        input_dir,
        f"v{config['version']:03d}"
        if isinstance(config["version"], int)
        else config["version"],
    )

    dataset_path = input_dir / "occupancy_grid.npy"

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset {dataset_path} does not exist")

    return dataset_path, load_grid_metadata(dataset_path)


def load_grid_metadata(dataset_path: Path) -> dict:
    metadata_path = dataset_path.with_name("metadata.json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata for dataset is missing. {metadata_path} does not exist"
        )
    with metadata_path.open(encoding="utf-8") as file:
        return json.load(file)


# def load_dataset_splits(
#     config: dict, model_path: Path, split_types: list[str]
# ) -> tuple[
#     OccupancyGridDataset | None,
#     OccupancyGridDataset | None,
#     OccupancyGridDataset | None,
# ]:
#     if "categories" in config:
#         value = config["categories"]
#     elif "category" in config:
#         value = config["category"]
#     elif "name" in config:
#         value = config["name"]
#     else:
#         raise KeyError("Expected 'categories', 'category', or 'name' in config.")

#     categories = [value] if isinstance(value, str) else value

#     train_datasets = []
#     val_datasets = []
#     test_datasets = []
#     for category in categories:
#         dataset_path, metadata = get_dataset_path({**config, "category": category})
#         split_path = get_split_path(model_path, category)
#         splits = load_split_indices(split_path)

#         if "train" in split_types:
#             train_datasets.append(
#                 OccupancyGridDataset(
#                     root=dataset_path.parent,
#                     split="train",
#                     in_memory=config.get("in_memory", False),
#                     limit=config.get("limits", {}).get("train"),
#                     filename="occupancy_grid",
#                     indices=splits["train"],
#                 )
#             )
#         if "val" in split_types:
#             val_datasets.append(
#                 OccupancyGridDataset(
#                     root=dataset_path.parent,
#                     split="val",
#                     in_memory=config.get("in_memory", False),
#                     limit=config.get("limits", {}).get("val"),
#                     filename="occupancy_grid",
#                     indices=splits["val"],
#                 )
#             )
#         if "test" in split_types:
#             test_datasets.append(
#                 OccupancyGridDataset(
#                     root=dataset_path.parent,
#                     split="test",
#                     in_memory=config.get("in_memory", False),
#                     limit=config.get("limits", {}).get("test"),
#                     filename="occupancy_grid",
#                     indices=splits["test"],
#                 )
#             )

#     train_dataset = (
#         OccupancyGridDataset.concatenate(train_datasets) if train_datasets else None
#     )
#     val_dataset = (
#         OccupancyGridDataset.concatenate(val_datasets) if val_datasets else None
#     )
#     test_dataset = (
#         OccupancyGridDataset.concatenate(test_datasets) if test_datasets else None
#     )

#     return train_dataset, val_dataset, test_dataset
