"""Compare a trained custom PPO actor and heuristic policies on the same grids."""

import argparse
from itertools import count
from math import tau
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from matplotlib.figure import Figure
from pydantic import PositiveInt

from tactex.configs import FileConfig
from tactex.rl.actions import Action
from tactex.rl.config import PolicyConfig, TrainConfig
from tactex.rl.env import TactexEnv
from tactex.rl.manager import (
    ActionManager,
    DatasetManager,
    EnvManager,
    PolicyManager,
    ReconstructorManager,
    RewardManager,
)
from tactex.rl.networks import ActorNetwork
from tactex.rl.observation import Observation, ObservationMapper
from tactex.rl.policy import TactexPolicy
from tactex.settings import get_settings

BASELINES = ("random", "radial.random", "radial.uniform", "radial.vandercorput")


class EvaluationConfig(FileConfig):
    ppo_config: Path
    run_name: str | None = None
    actor_path: Path | None = None
    unet_path: Path | None = None
    device: str | None = None
    split: Literal["val", "test"] = "val"
    num_envs: PositiveInt | None = None

    def resolve_actor(self) -> Path:
        root = get_settings().models_root / "ppo_custom"
        if self.actor_path and self.run_name:
            raise ValueError("Set either run_name or actor_path in evaluation.yaml.")
        if self.actor_path:
            return self.actor_path.expanduser()
        if self.run_name:
            return root / self.run_name / "ppo_actor.pt"
        latest = max(
            root.glob("*/ppo_actor.pt"),
            key=lambda p: p.stat().st_mtime_ns,
            default=None,
        )
        if latest is None:
            raise FileNotFoundError(
                f"No PPO actor in {root}. Set actor_path in evaluation.yaml."
            )
        return latest


class CustomPPOPolicy(TactexPolicy):
    def __init__(self, env: TactexEnv, cfg: TrainConfig, actor_path: Path):
        super().__init__(env.action_mapper)
        self.device = cfg.device
        self.actor = ActorNetwork(
            env.single_observation_space, cfg.ppo.actor_observation_keys
        )
        checkpoint = torch.load(actor_path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(checkpoint["model_state_dict"])
        self.actor.to(self.device).eval()

    def act(self, observation: Observation, deterministic: bool = False) -> Action:
        grids = np.concatenate(
            [observation[k] for k in self.actor.observation_keys], axis=1
        )
        distribution = self.actor(torch.as_tensor(grids, device=self.device))
        angles = distribution.base_dist.loc if deterministic else distribution.sample()
        return self.action_mapper.from_angles(angles.remainder(tau).cpu().numpy())

    def reset(self) -> None:
        pass


def build_env(cfg: TrainConfig, split: Literal["val", "test"]) -> TactexEnv:
    path = cfg.reconstructor.model.checkpoint_path
    if path is None:
        raise ValueError("Evaluation requires a reconstruction checkpoint.")
    model, _ = ReconstructorManager(cfg.reconstructor).build()
    dataset = DatasetManager(cfg.dataset).build(
        split, model_path=get_settings().models_root / path
    )
    resolution = cfg.dataset.resolution
    return EnvManager(cfg.env).build(
        dataset=dataset,
        reconstruction_model=model.to(cfg.device),
        reward_function=RewardManager(cfg.reward).build(),
        action_mapper=ActionManager(cfg.action).build(resolution),
        observation_mapper=ObservationMapper(resolution),
        resolution=resolution,
    )


@torch.inference_mode()
def evaluate(env: TactexEnv, policy: TactexPolicy, indices: np.ndarray) -> np.ndarray:
    """Return mean per-grid IoU after each ray, using the PPO training threshold."""
    iou = np.zeros(env.max_rays)
    for start in range(0, len(indices), env.num_envs):
        obs, _ = env.reset(indices=indices[start : start + env.num_envs])
        policy.reset()
        target = env.state.occupancy_grids
        for step in range(env.max_rays):
            action = policy(obs)
            obs, *_ = env.step(action)
            predicted = obs["predictions"][:, 0] > 0.5
            intersection = (predicted & target).sum(axis=(1, 2))
            union = (predicted | target).sum(axis=(1, 2))
            iou[step] += (intersection / np.maximum(union, 1)).sum()
    return iou / len(indices)


def load_config() -> EvaluationConfig:
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument("--config", dest="ppo_config", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-name")
    source.add_argument("--actor-path", type=Path)
    parser.add_argument("--unet-path", type=Path)
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument(
        "--num-envs", type=int, help="Limit the total number of grids per policy."
    )
    parser.add_argument("--device")
    overrides = vars(parser.parse_args())
    defaults = EvaluationConfig.from_file(
        get_settings().config_root / "evaluation.yaml"
    )
    if "run_name" in overrides or "actor_path" in overrides:
        defaults.run_name = defaults.actor_path = None
    return EvaluationConfig.model_validate(defaults.model_dump() | overrides)


def main() -> None:
    args = load_config()
    cfg = TrainConfig.from_file(args.ppo_config)
    if cfg.ppo is None or not cfg.ppo.custom or cfg.env.sb3:
        raise ValueError("Use a custom PPO config for this comparison.")
    if args.unet_path:
        cfg.reconstructor.model.checkpoint_path = args.unet_path.expanduser().resolve()
    if args.device:
        cfg.device = torch.device(args.device)
    elif cfg.device.type == "cuda" and not torch.cuda.is_available():
        cfg.device = torch.device("cpu")

    actor_path = args.resolve_actor()
    print(f"Actor: {actor_path}")
    env = build_env(cfg, args.split)
    indices = np.random.default_rng(cfg.seed).permutation(len(env.dataset))[
        : args.num_envs
    ]
    if not len(indices):
        raise ValueError(f"Empty {args.split} split.")

    policies = {"custom.ppo": CustomPPOPolicy(env, cfg, actor_path)}
    for name in BASELINES:
        policies[name] = PolicyManager(PolicyConfig(type=name)).build(
            env.action_mapper, env.max_rays
        )

    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    rays = np.arange(1, env.max_rays + 1)
    for name, policy in policies.items():
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        policy.action_space.seed(cfg.seed)
        scores = evaluate(env, policy, indices)
        ax.plot(rays, scores, marker="o", markersize=4, label=name)
    env.close()

    ax.set(
        title=f"{args.split} | {len(indices)} grids | seed {cfg.seed}",
        xlabel="Number of rays",
        ylabel="Mean IoU",
        ylim=(0, None),
    )
    ax.set_xticks(rays[:: max(1, len(rays) // 20)])
    ax.grid(alpha=0.25)
    ax.legend()
    for i in count(1):
        output = actor_path.with_name(f"iou_{args.split}_{i:03d}.png")
        try:
            with output.open("xb") as file:
                fig.savefig(file, format="png", dpi=160)
            break
        except FileExistsError:
            continue
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
