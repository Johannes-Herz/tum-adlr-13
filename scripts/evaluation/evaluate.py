# scripts/evaluation/evaluate.py
"""Evaluate reconstruction models on the same shapes and rays.

Every run of a project, or only some runs (paths inside models/reconstruction/):
uv run python scripts/evaluation/evaluate.py reconstruction configs/evaluation/reconstruction.yaml --models <project>
uv run python scripts/evaluation/evaluate.py reconstruction configs/evaluation/reconstruction.yaml --models <project>/<run id> <project>/<run id>

Results are saved in evaluations/reconstruction/<project>/<run id>/<name>/. Models that are
already evaluated are skipped.
"""

import argparse
from pathlib import Path

from tactex.evaluation.config import ReconstructionEvalConfig
from tactex.evaluation.reconstruction import ReconstructionEvalManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["reconstruction"])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="run folders, project folders or wandb://<entity>/<project>/<run id>:best",
    )
    parser.add_argument(
        "--force", action="store_true", help="evaluate again and replace old results"
    )
    parser.add_argument("--device", help="use this device instead of the config's")
    args = parser.parse_args()

    config = ReconstructionEvalConfig.from_file(args.config)
    if args.device is not None:
        config = ReconstructionEvalConfig.model_validate(
            config.model_dump() | {"device": args.device}
        )
    ReconstructionEvalManager(config).run(args.models, force=args.force)


if __name__ == "__main__":
    main()
