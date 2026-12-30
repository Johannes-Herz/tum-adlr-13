import argparse
from pathlib import Path

from tactex.shapes.shapenet.config import ShapeNetConfig
from tactex.shapes.shapenet.manager import ShapeNetManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract ShapeNet categories from a YAML config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/datasets/shapenet/airplane.yaml"),
        help="ShapeNet YAML file (default: airplane.yaml).",
    )
    args = parser.parse_args()

    config = ShapeNetConfig.from_file(args.config)

    manager = ShapeNetManager(config)
    manager.download()
    manager.extract()


if __name__ == "__main__":
    main()
