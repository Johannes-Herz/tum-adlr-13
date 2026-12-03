from argparse import ArgumentParser, Namespace
from pathlib import Path

from tactex.shapes.primitives.config import (
    GenerationConfig,
)
from tactex.shapes.primitives.manager import PrimitiveManager


def main(generation_config: GenerationConfig) -> dict[str, Path]:
    manager: PrimitiveManager = PrimitiveManager(generation_config=generation_config)
    return manager.run()


if __name__ == "__main__":
    parser: ArgumentParser = ArgumentParser()

    parser.add_argument(
        "--config", type=Path, required=True, help="Path to a YAML config file."
    )

    args: Namespace = parser.parse_args()

    generation_config: GenerationConfig = (
        GenerationConfig.from_file(args.config) if args.config else GenerationConfig()
    )
    main(generation_config=generation_config)
