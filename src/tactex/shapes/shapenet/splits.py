import json
from pathlib import Path

import numpy as np

from tactex.settings import get_settings


def _get_ids_for_category(root: Path, category: str) -> list[str]:
    """Load the list of IDs for a given category from the mesh directory."""
    category_dir: Path = root / category
    if not category_dir.exists():
        raise FileNotFoundError(f"Category directory {category_dir} does not exist.")

    sub_folders: list[Path] = [f for f in category_dir.iterdir() if f.is_dir()]
    ids: list[str] = [f.name for f in sub_folders if (f / "models").exists()]
    return sorted(ids)


def split_category_ids(
    category: str,
    ratios: tuple[float, float, float],
    seed: int = 42,
) -> dict[str, list[str]]:
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {ratios}")

    shapenet_root: Path = get_settings().data_root / "extracted" / "shapenet"
    ids: list[str] = _get_ids_for_category(shapenet_root, category)
    rng: np.random.Generator = np.random.default_rng(seed)
    rng.shuffle(ids)
    n: int = len(ids)
    n_train: int = int(n * ratios[0])
    n_val: int = int(n * ratios[1])

    return {
        "ratios": ratios,
        "seed": seed,
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def split() -> None:
    """Split the ShapeNet dataset into train, val, and test sets for each category."""
    shapenet_root: Path = get_settings().data_root / "extracted" / "shapenet"
    categories: list[str] = [f.name for f in shapenet_root.iterdir() if f.is_dir()]
    print(f"Found {len(categories)} categories in ShapeNet: {categories}")
    splits: dict[str, dict[str, list[str]]] = {}
    for category in categories:
        splits[category] = split_category_ids(category, (0.8, 0.1, 0.1))
    with open(shapenet_root / "splits.json", "w") as f:
        json.dump(splits, f, indent=4)


if __name__ == "__main__":
    # split_config: ShapeNetSplitConfig = ShapeNetSplitConfig.from_file(
    #     get_settings().data_root / "extracted" / "shapenet" / "splits.json"
    # )
    # print(f"Loaded splits for categories:\n {str(split_config)}")
    split()
