from pathlib import Path

from tactex.rl.config import TrainConfig
from tactex.rl.manager import TrainManager

CONFIG_PATH = Path("configs/ppo.yaml")


def main() -> None:

    config = TrainConfig.from_file(CONFIG_PATH)
    train_manager = TrainManager(config)

    train_manager.train()


if __name__ == "__main__":
    main()
