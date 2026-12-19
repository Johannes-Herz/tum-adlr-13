"""Render a single validation episode using the actor selected in configs/ppo.yaml."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tactex.rl.config import TrainConfig
from tactex.rl.env import TactexEnv
from tactex.rl.manager import (
    ActionManager,
    DatasetManager,
    ReconstructorManager,
    RewardManager,
)
from tactex.rl.networks import ActorNetwork
from tactex.rl.observation import ObservationMapper
from tactex.rl.utils import actor_checkpoint
from tactex.settings import get_settings


@torch.inference_mode()
def rollout(env, actor, device, index):
    obs, _ = env.reset(indices=np.array([index]))
    snapshots = {0: obs["predictions"][0, 0].copy()}
    for step in range(1, env.max_rays + 1):
        angles = actor.predict_angles(actor.prepare(obs, device))
        obs, *_ = env.step(env.action_mapper.from_angles(angles.cpu().numpy()))
        snapshots[step] = obs["predictions"][0, 0].copy()
    return snapshots


def build_validation_env(cfg, dataset, *, num_envs=1):
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    model, _ = ReconstructorManager(cfg.reconstructor).build()
    size = cfg.dataset.resolution
    env = TactexEnv(
        num_envs=num_envs,
        dataset=dataset,
        reconstruction_model=model.to(device).eval(),
        max_rays=cfg.env.max_rays,
        reward_function=RewardManager(cfg.reward).build(),
        action_mapper=ActionManager(cfg.action).build(size),
        observation_mapper=ObservationMapper(size),
        resolution=size,
    )
    return env, device


def load_episode(description):
    settings = get_settings()
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", type=Path, default=settings.config_root / "ppo.yaml"
    )
    parser.add_argument(
        "--index", type=int, help="Index in the combined validation split"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = TrainConfig.from_file(args.config)
    if not cfg.visualization_run_name or cfg.ppo is None:
        parser.error("Set visualization_run_name and ppo in the config.")
    path = actor_checkpoint(
        settings.models_root / "ppo_custom" / cfg.visualization_run_name
    )
    dataset = DatasetManager(cfg.dataset).build(split="val")
    seed = cfg.seed if args.seed is None else args.seed
    index = cfg.visualization_index if args.index is None else args.index
    if index is None:
        index = int(np.random.default_rng(seed).integers(len(dataset)))
    if not 0 <= index < len(dataset):
        parser.error(f"Expected a validation index between 0 and {len(dataset) - 1}.")
    env, device = build_validation_env(cfg, dataset)
    try:
        actor = ActorNetwork(
            env.single_observation_space, cfg.ppo.actor_observation_keys
        )
        actor.load_checkpoint(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        torch.manual_seed(seed)
        snapshots = rollout(env, actor.to(device).eval(), device, index)
        return env.state, snapshots, index, seed, path.parent, args.output
    finally:
        env.close()
