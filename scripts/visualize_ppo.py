"""Plot a PPO actor's reconstruction progress on distinct validation objects."""

import argparse
from itertools import count
from math import tau
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from tactex.data.split import load_grid_metadata
from tactex.rl.config import DatasetConfig, TrainConfig
from tactex.rl.env import TactexEnv
from tactex.rl.manager import ActionManager, ReconstructorManager, RewardManager
from tactex.rl.networks import ActorNetwork
from tactex.rl.observation import ObservationMapper
from tactex.rl.trainer import iter_grid_split
from tactex.rl.utils import actor_checkpoint
from tactex.settings import get_settings
from tactex.visualization.policies import plot_reconstruction_row, ray_legend

NUM_SHAPES = 8
INTERVAL = 4


def sample_validation_grids(
    dataset: DatasetConfig, unet_path: Path, grids_path: Path | None, seed: int | None
) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    config = dataset.model_dump()
    config["categories"] = (
        [dataset.name] if isinstance(dataset.name, str) else dataset.name
    )
    config["version"] = f"v{dataset.version:03d}"
    candidates = []
    for category, path, grids, indices in iter_grid_split(
        unet_path, config, grids_path, split="val"
    ):
        try:
            views = int(load_grid_metadata(path)["samples_per_object"])
        except FileNotFoundError:
            views = 1  # Standalone grids may have no object metadata.
        if views < 1 or len(grids) % views:
            raise ValueError(f"Invalid samples_per_object for {path}.")

        # Keep one random projection per object.
        indices = rng.permutation(indices[: dataset.limits.get("val")])
        _, first = np.unique(indices // views, return_index=True)
        candidates.extend((category, i, grids) for i in indices[first])

    if not candidates:
        raise ValueError("No validation objects available.")
    rng.shuffle(candidates)
    selected = candidates[:NUM_SHAPES]
    labels = [f"{category}\nGrid {i}" for category, i, _ in selected]
    return np.stack([grids[i] for _, i, grids in selected]), labels


@torch.inference_mode()
def visualize(
    env: TactexEnv, actor: ActorNetwork, labels: list[str], device: torch.device
) -> Figure:
    obs, _ = env.reset(indices=np.arange(env.num_envs))
    snapshots = {}
    for step in range(1, env.max_rays + 1):
        inputs = np.concatenate([obs[key] for key in actor.observation_keys], axis=1)
        angles = actor(torch.as_tensor(inputs, device=device)).sample().remainder(tau)
        obs, *_ = env.step(env.action_mapper.from_angles(angles.cpu().numpy()))
        if step % INTERVAL == 0:
            snapshots[step] = obs["predictions"][:, 0]

    columns = len(snapshots) + 1
    size = (max(6, 2.25 * columns), 2.25 * len(labels) + 1.5)
    fig = Figure(figsize=size, layout="constrained")
    axes = fig.subplots(
        len(labels), columns, squeeze=False, subplot_kw={"xticks": [], "yticks": []}
    )
    for row, target in enumerate(env.state.occupancy_grids):
        axes[row, 0].set_ylabel(labels[row])
        image, handles = plot_reconstruction_row(
            axes[row],
            target,
            {s: pred[row] for s, pred in snapshots.items()},
            env.state.ray_angles_deg[row],
            env.state.ray_contact_points[row],
            cmap="coolwarm",
        )

    for ax, step in zip(axes[0, :-1], snapshots, strict=True):
        ax.set_title(f"After {step} rays")
    axes[0, -1].set_title("Ground truth")
    ray_legend(fig, handles, f"Latest {INTERVAL} rays", "outside upper center")
    fig.colorbar(
        image,
        ax=axes,
        location="bottom",
        pad=0.02,
        shrink=0.55,
        label="Predicted occupancy probability",
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-name", help="Run directory under models/ppo_custom.")
    source.add_argument("--actor-path", type=Path)
    parser.add_argument("--unet-path", "--unet-checkpoint-path", type=Path)
    parser.add_argument("--grids-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-rays", type=int)
    parser.add_argument(
        "--seed", type=int, help="Reproduce object selection and actor sampling."
    )
    parser.add_argument("--device")
    args = parser.parse_args()
    cfg = TrainConfig.from_file(args.config)
    if cfg.ppo is None:
        parser.error("The config must specify the PPO actor observation keys.")
    max_rays = cfg.env.max_rays if args.max_rays is None else args.max_rays
    if max_rays < INTERVAL or max_rays % INTERVAL:
        parser.error(f"--max-rays must be a positive multiple of {INTERVAL}.")
    device = torch.device(args.device or cfg.device)
    if not args.device and device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    root = get_settings().models_root
    if args.actor_path:
        actor_path = args.actor_path.expanduser()
    else:
        run_name = args.run_name or cfg.visualization_run_name
        if not run_name:
            parser.error("Set visualization_run_name in the config or pass --run-name or --actor-path.")
        actor_path = actor_checkpoint(root / "ppo_custom" / run_name)
    model = cfg.reconstructor.model
    if args.unet_path:
        model.checkpoint_path = args.unet_path.expanduser().resolve()
    if model.checkpoint_path is None:
        parser.error(
            "Specify a reconstruction checkpoint in the config or with --unet-path."
        )
    unet_path = root / model.checkpoint_path
    checkpoint = torch.load(actor_path, map_location="cpu", weights_only=True)
    reconstructor, _ = ReconstructorManager(cfg.reconstructor).build()
    grids, labels = sample_validation_grids(
        cfg.dataset, unet_path, args.grids_path, args.seed
    )
    resolution = cfg.dataset.resolution
    env = TactexEnv(
        num_envs=len(grids),
        dataset=grids,
        reconstruction_model=reconstructor.to(device),
        max_rays=max_rays,
        reward_function=RewardManager(cfg.reward).build(),
        action_mapper=ActionManager(cfg.action).build(resolution),
        observation_mapper=ObservationMapper(resolution),
        resolution=resolution,
    )
    actor = ActorNetwork(env.single_observation_space, cfg.ppo.actor_observation_keys)
    actor.load_state_dict(checkpoint["model_state_dict"])
    if args.seed is not None:
        torch.manual_seed(args.seed)
    figure = visualize(env, actor.to(device).eval(), labels, device)
    env.close()

    if args.output:
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160)
    else:
        for i in count(1):
            output = actor_path.parent / f"ppo_progression_{i:03d}.png"
            try:
                with output.open("xb") as file:
                    figure.savefig(file, format="png", dpi=160)
                break
            except FileExistsError:
                continue
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
