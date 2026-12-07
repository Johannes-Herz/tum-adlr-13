import argparse

import torch

from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.trainer import PPOTrainer


def main() -> None:
    defaults = PPOArgs()
    parser = argparse.ArgumentParser(
        description="Train the tactile ray-selection policy."
    )
    parser.add_argument("--grids-path", default=defaults.grids_path)
    parser.add_argument("--unet-checkpoint-path", default=defaults.unet_checkpoint_path)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--num-envs", type=int, default=defaults.num_envs)
    parser.add_argument("--num-rollouts", type=int, default=defaults.num_rollouts)
    parser.add_argument(
        "--num-steps-per-rollout", type=int, default=defaults.num_steps_per_rollout
    )
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false")
    parser.set_defaults(use_wandb=defaults.use_wandb)
    args = PPOArgs(**vars(parser.parse_args()))

    trainer = PPOTrainer(args)
    try:
        trainer.train()
        torch.save(
            {
                "model_state_dict": trainer.actor.state_dict(),
                "in_channels": trainer.observation_shape[0],
            },
            "ppo_actor.pt",
        )
    finally:
        trainer.envs.close()


if __name__ == "__main__":
    main()
