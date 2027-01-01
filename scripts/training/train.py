# scripts/training/train.py
"""Train a reconstruction model or an RL agent from one or more YAML configs.

uv run python scripts/training/train.py reconstruction configs/reconstruction/primitives/circle/train.yaml
uv run python scripts/training/train.py rl configs/rl/03624134/ppo.yaml
uv run python scripts/training/train.py reconstruction configs/reconstruction/primitives/circle/sweep.yaml --sweep

Several configs are trained one after another. If one fails, the others still run:
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/resunet/candidates/*.yaml
"""

import argparse
import sys
import traceback
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["reconstruction", "rl"])
    parser.add_argument("configs", type=Path, nargs="+", metavar="config")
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

    failed: list[str] = []
    for i, config in enumerate(args.configs, start=1):
        print(f"=== [{i}/{len(args.configs)}] {config}", flush=True)
        try:
            manager = TrainManager(TrainConfig.from_file(config))
            if args.sweep:
                manager.sweep()
            else:
                manager.train()
        except Exception:  # noqa: BLE001 - keep training the other configs
            traceback.print_exc()
            failed.append(str(config))

    if failed:
        sys.exit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
