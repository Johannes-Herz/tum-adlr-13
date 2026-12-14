# scripts/train.py
"""Train a reconstruction model or an RL agent from a YAML config.

uv run python scripts/train.py reconstruction configs/reconstruction/primitives/circle/train.yaml
uv run python scripts/train.py rl configs/rl/03624134/ppo.yaml
uv run python scripts/train.py reconstruction configs/reconstruction/primitives/circle/sweep.yaml --sweep
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["reconstruction", "rl"])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--sweep", action="store_true", help="run the config's wandb sweep"
    )
    args = parser.parse_args()

    if args.kind == "reconstruction":
        from tactex.reconstruction.config import TrainConfig
        from tactex.reconstruction.manager import TrainManager
    else:
        from tactex.rl.config import TrainConfig
        from tactex.rl.manager import TrainManager

    manager = TrainManager(TrainConfig.from_file(args.config))
    if args.sweep:
        manager.sweep()
    else:
        manager.train()


if __name__ == "__main__":
    main()
