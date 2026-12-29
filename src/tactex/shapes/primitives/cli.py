from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from tactex.shapes.primitives.config import GenerationConfig
from tactex.shapes.primitives.manager import PrimitiveManager


def _build_parser() -> ArgumentParser:
    parser: ArgumentParser = ArgumentParser(
        description="Generate primitive occupancy grid datasets."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to a YAML config file."
    )
    parser.add_argument(
        "--allow-seed-reuse",
        action="store_true",
        help="Allow generating a new version with a seed that was already used.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args: Namespace = _build_parser().parse_args(argv)

    generation_config: GenerationConfig = GenerationConfig.from_file(args.config)
    saved_paths: dict[str, Path] = PrimitiveManager(
        generation_config=generation_config
    ).run(allow_seed_reuse=args.allow_seed_reuse)
    for primitive, path in saved_paths.items():
        print(f"[{primitive}] saved to: {path}")


if __name__ == "__main__":
    main()
