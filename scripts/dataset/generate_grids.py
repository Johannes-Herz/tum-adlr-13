import argparse
from pathlib import Path

from tactex.shapes.shapenet.config import ShapeNetConfig
from tactex.shapes.shapenet.manager import ShapeNetManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate versioned ShapeNet train, val, and test grids."
    )
    parser.add_argument("--config", type=Path, required=True, help="ShapeNet YAML file.")
    args = parser.parse_args()

    config = ShapeNetConfig.from_file(args.config)
    manager = ShapeNetManager(config)
    manager.ensure_splits()
    for category in config.categories:
        output_path = manager.generate(category)
        print(f"{category}: {output_path}")


if __name__ == "__main__":
    main()
