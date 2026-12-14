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
from tactex.data.split import load_grid_metadata
from tactex.reconstruction.data import OccupancyGridDataset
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
from tactex.rl.utils import actor_checkpoint, grid_iou
from tactex.settings import get_settings
from tactex.visualization.policies import (
    PolicyResult,
    plot_angles,
    plot_comparison,
    plot_iou,
)

BASELINES = ("random", "radial.random", "radial.uniform", "radial.vandercorput")


class EvaluationConfig(FileConfig):
    ppo_config: Path
    run_name: str | None = None
    actor_path: Path | None = None
    unet_path: Path | None = None
    device: str | None = None
    split: Literal["val", "test"] = "val"
    num_envs: PositiveInt | None = None
    only_ppo: bool = False

    def resolve_actor(self) -> Path:
        root = get_settings().models_root / "ppo_custom"
        if self.actor_path and self.run_name:
            raise ValueError("Set either run_name or actor_path in evaluation.yaml.")
        if self.actor_path:
            return self.actor_path.expanduser()
        if self.run_name:
            return actor_checkpoint(root / self.run_name)
        candidates = map(actor_checkpoint, root.glob("*"))
        latest = max(
            (path for path in candidates if path.is_file()),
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


def grid_info(
    dataset: OccupancyGridDataset, indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Group views of each object and pick up to two examples across categories."""
    parts = dataset._combined.datasets if dataset._combined else [dataset]
    categories = np.empty(len(indices), dtype=object)
    grids = np.empty_like(indices)
    objects = np.empty(len(indices), dtype=object)
    offset = 0
    for part in parts:
        mask = (indices >= offset) & (indices < offset + len(part))
        ids = indices[mask] - offset
        offset += len(part)
        views = 1
        if part.indices is not None:
            ids = part.indices[ids]
            views = load_grid_metadata(part.root / "occupancy_grid.npy")[
                "samples_per_object"
            ]
        category = part.root.parents[1].name
        categories[mask] = category
        grids[mask] = ids
        objects[mask] = [f"{category}/{i}" for i in ids // views]

    _, first = np.unique(categories, return_index=True)
    if len(first) == 1:
        _, first = np.unique(objects, return_index=True)
    examples = np.sort(first)[:2]
    labels = [f"{categories[i]} · Grid {grids[i]}" for i in examples]
    return objects, examples, labels


@torch.inference_mode()
def evaluate(
    env: TactexEnv, policy: TactexPolicy, indices: np.ndarray, examples: np.ndarray
) -> PolicyResult:
    """Collect per-grid IoU and rays, keeping predictions only for the examples."""
    iou = np.empty((len(indices), env.max_rays))
    angles = np.empty((*iou.shape, 2), dtype=np.float32)
    contacts = np.empty((len(examples), env.max_rays, 2), dtype=np.int32)
    shape = (len(examples), env.resolution, env.resolution)
    steps = np.ceil(np.linspace(0, env.max_rays, 5)[1:]).astype(int)
    snapshots = {s: np.empty(shape, dtype=np.float32) for s in steps}
    for start in range(0, len(indices), env.num_envs):
        batch = slice(start, start + env.num_envs)
        selected = (examples >= start) & (examples < batch.stop)
        rows = examples[selected] - start
        obs, _ = env.reset(indices=indices[batch])
        policy.reset()
        target = env.state.occupancy_grids
        for step in range(env.max_rays):
            obs, *_ = env.step(policy(obs))
            predictions = obs["predictions"][:, 0]
            iou[batch, step] = grid_iou(predictions, target)
            if step + 1 in snapshots:
                snapshots[step + 1][selected] = predictions[rows]
        angles[batch] = env.state.ray_angles_deg
        contacts[selected] = env.state.ray_contact_points[rows]
    return PolicyResult(iou, angles, contacts, snapshots)


def save_plots(figures: dict[str, Figure], folder: Path, split: str) -> None:
    for i in count(1):
        paths = {name: folder / f"{name}_{split}_{i:03d}.png" for name in figures}
        if not any(path.exists() for path in paths.values()):
            break
    for name, path in paths.items():
        with path.open("xb") as file:
            figures[name].savefig(file, format="png", dpi=160)
        print(f"Saved {path}")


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
    parser.add_argument("--only-ppo", action=argparse.BooleanOptionalAction)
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
    if not args.only_ppo:
        for name in BASELINES:
            policies[name] = PolicyManager(PolicyConfig(type=name)).build(
                env.action_mapper, env.max_rays
            )

    objects, examples, labels = grid_info(env.dataset, indices)
    targets = env.dataset[indices[examples]]
    results = {}
    for name, policy in policies.items():
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        policy.action_space.seed(cfg.seed)
        results[name] = evaluate(env, policy, indices, examples)
    env.close()

    figures = {
        "iou": plot_iou(results, objects, cfg.seed),
        "angles": plot_angles(results),
        "comparison": plot_comparison(results, examples, targets, labels),
    }
    for fig in figures.values():
        fig.suptitle(f"{args.split} | grids {len(indices)} | seed {cfg.seed}")
    save_plots(figures, actor_path.parent, args.split)


if __name__ == "__main__":
    main()
