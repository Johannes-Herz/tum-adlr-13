# scripts/evaluation/evaluate.py
"""Evaluate reconstruction models on the same shapes and rays.

uv run python scripts/evaluation/evaluate.py reconstruction configs/evaluation/<config>.yaml
uv run python scripts/evaluation/evaluate.py reconstruction configs/evaluation/<config>.yaml --device cpu

Results are saved next to each model, in evaluations/<name>/. Models that are already
evaluated with the same settings are skipped.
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
    parser.add_argument("--device", help="use this device instead of the config's")
    args = parser.parse_args()

    config = ReconstructionEvalConfig.from_file(args.config)
    if args.device is not None:
        config = ReconstructionEvalConfig.model_validate(
            config.model_dump() | {"device": args.device}
        )
    ReconstructionEvalManager(config).run()


if __name__ == "__main__":
    main()
