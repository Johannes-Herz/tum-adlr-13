from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from tactex.shapes.shapenet.config import ShapeNetConfig
from tactex.shapes.shapenet.manager import ShapeNetManager


def _build_parser() -> ArgumentParser:
    parser: ArgumentParser = ArgumentParser(
        description="Download, extract, split, and generate ShapeNet occupancy grid datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        nargs="+",
        required=True,
        help="Path to one or more YAML config files.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading ShapeNet archives.",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extracting ShapeNet archives.",
    )
    parser.add_argument(
        "--allow-seed-reuse",
        action="store_true",
        help="Allow generating a new version with a seed that was already used.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args: Namespace = _build_parser().parse_args(argv)

    # Load every config first, so a typo in the last one fails before any generation.
    configs: list[ShapeNetConfig] = [
        ShapeNetConfig.from_file(path) for path in args.config
    ]
    for config in configs:
        saved_paths: dict[str, Path] = ShapeNetManager(config).run(
            download=not args.skip_download,
            extract=not args.skip_extract,
            allow_seed_reuse=args.allow_seed_reuse,
        )
        for category, path in saved_paths.items():
            print(f"[{category}] saved to: {path}")


if __name__ == "__main__":
    main()
