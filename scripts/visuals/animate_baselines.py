"""Animate Random, Van der Corput and Uncertainty Greedy on one validation grid."""

import argparse
from pathlib import Path

import numpy as np
import torch
from animate_ppo_rays import render
from ppo_episode import build_validation_env

from tactex.rl.config import TrainConfig
from tactex.rl.manager import DatasetManager
from tactex.rl.policy import (
    RandomPolicy,
    UncertaintyGreedyPolicy,
    VanDerCorputRadialPolicy,
)
from tactex.settings import get_settings


@torch.inference_mode()
def rollout(env, policy, index, seed):
    policy.reset()
    policy.action_space.seed(seed)
    obs, _ = env.reset(seed=seed, indices=np.array([index]))
    predictions = {0: obs["predictions"][0, 0].copy()}
    for step in range(1, env.max_rays + 1):
        obs, *_ = env.step(policy.act(obs))
        predictions[step] = obs["predictions"][0, 0].copy()
    return predictions


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=settings.config_root / "ppo.yaml"
    )
    parser.add_argument(
        "--index", type=int, help="Index in the combined validation split"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    cfg = TrainConfig.from_file(args.config)
    seed = cfg.seed if args.seed is None else args.seed
    index = cfg.visualization_index if args.index is None else args.index
    dataset = DatasetManager(cfg.dataset).build(split="val")
    if index is None:
        index = int(np.random.default_rng(seed).integers(len(dataset)))
    if not 0 <= index < len(dataset):
        parser.error(f"Expected a validation index between 0 and {len(dataset) - 1}.")
    directory = args.output_dir or settings.models_root / "ppo_custom" / "baselines"
    directory.mkdir(parents=True, exist_ok=True)
    env, _ = build_validation_env(cfg, dataset)
    try:
        mapper = env.action_mapper
        policies = [
            ("random", "Random", RandomPolicy(mapper)),
            (
                "vandercorput",
                "Van der Corput",
                VanDerCorputRadialPolicy(mapper, env.max_rays),
            ),
            (
                "uncertainty_greedy",
                "Uncertainty Greedy",
                UncertaintyGreedyPolicy(mapper),
            ),
        ]
        for name, title, policy in policies:
            predictions = rollout(env, policy, index, seed)
            output = directory / f"{name}_val_{index}_seed_{seed}.gif"
            render(
                env.state, predictions, index, output, title=title, show_target=False
            )
            print(f"Saved {output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
