"""Create a fixed object-level split next to each ShapeNet occupancy_grid.npy."""

import argparse

import numpy as np

from tactex.data.split import get_dataset_path, load_split_indices, split_indices
from tactex.settings import SPLIT_SEED


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", required=True)
    parser.add_argument("--version", required=True, help="Dataset version, e.g. v002")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    args = parser.parse_args()

    for category in args.categories:
        grid_path, metadata = get_dataset_path(
            {
                "source": "shapenet",
                "category": category,
                "resolution": args.resolution,
                "version": args.version,
            }
        )
        grids = np.load(grid_path, mmap_mode="r")
        if grids.shape != (
            metadata["number_of_samples"],
            args.resolution,
            args.resolution,
        ):
            parser.error(f"Grid shape {grids.shape} does not match dataset {grid_path}")

        splits = split_indices(
            grid_count=len(grids),
            samples_per_object=metadata["samples_per_object"],
            num_objects=metadata["num_objects"],
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=SPLIT_SEED,
        )
        path = grid_path.with_name("split_indices.npz")
        if path.exists():
            saved = load_split_indices(path)
            if any(not np.array_equal(saved[k], v) for k, v in splits.items()):
                parser.error(
                    f"Different split already exists at {path}. Refusing to overwrite."
                )
            print(f"Already up to date: {path}")
            continue

        with path.open("xb") as file:
            np.savez_compressed(file, **splits)
        counts = ", ".join(f"{name}={len(rows)}" for name, rows in splits.items())
        print(f"Saved {path} ({counts})")


if __name__ == "__main__":
    main()
