"""Show the trained PPO actor's reconstruction progress on validation grids."""

import argparse
import json
from itertools import count
from math import tau
from pathlib import Path

import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from tactex.rl.config import DatasetConfig, TrainConfig
from tactex.rl.env import TactexEnv
from tactex.rl.manager import ActionManager, ReconstructorManager, RewardManager
from tactex.rl.networks import ActorNetwork
from tactex.rl.observation import ObservationMapper
from tactex.rl.trainer import iter_grid_split
from tactex.sensing.raycasting import cast, traverse
from tactex.settings import get_settings
from tactex.typing import Ray2D

NEW_RAY_COLOR = "#ff69a8"
OLD_RAY_COLOR = "#cdf5ff"
NUM_SHAPES = 8


def sample_validation_grids(
    unet_path: Path,
    dataset: DatasetConfig,
    grids_override: Path | None,
    rng: np.random.Generator,
) -> list[tuple[str, int, np.ndarray]]:
    categories = [dataset.name] if isinstance(dataset.name, str) else dataset.name
    dataset_config = {
        **dataset.model_dump(),
        "categories": categories,
        "version": f"v{dataset.version:03d}",
    }
    candidates = []
    for category, grid_path, grids, indices in iter_grid_split(
        unet_path, dataset_config, grids_override, split="val"
    ):
        metadata_path = grid_path.with_name("metadata.json")
        samples_per_object = 1
        if metadata_path.is_file():
            with metadata_path.open(encoding="utf-8") as file:
                samples_per_object = int(json.load(file)["samples_per_object"])
        if samples_per_object < 1 or len(grids) % samples_per_object:
            raise ValueError(f"{metadata_path} does not match the grid file.")

        # Pick one validation projection per object before sampling shapes.
        shuffled = rng.permutation(indices[: dataset.limits.get("val")])
        _, first = np.unique(shuffled // samples_per_object, return_index=True)
        candidates.extend((category, int(index), grids) for index in shuffled[first])

    if len(candidates) < NUM_SHAPES:
        raise ValueError(
            f"The validation split must contain at least {NUM_SHAPES} objects."
        )
    sampled = rng.choice(len(candidates), size=NUM_SHAPES, replace=False)
    return [candidates[i] for i in sampled]


def visible_ray(rays: Ray2D, grid: np.ndarray) -> tuple[np.ndarray, bool]:
    # Use the same raycaster as TactexEnv to find this ray's first contact,
    # including contacts on cells that an earlier ray already discovered.
    traversals = traverse(rays, grid.shape[0])
    occupied = cast(grid[None], traversals, np.ones((1, 1), dtype=np.int64))[0, 0]
    contacts = np.argwhere(occupied)
    segment = rays[0, 0].copy()
    if contacts.size:
        # Grid cells span integer boundaries. Draw the marker at the cell center.
        segment[1] = contacts[0] + 0.5
    return segment, bool(contacts.size)


@torch.inference_mode()
def draw_predictions(
    axes: np.ndarray,
    env: TactexEnv,
    actor: ActorNetwork,
    device: torch.device,
    grid_index: int,
) -> None:
    observation, _ = env.reset(indices=np.array([grid_index]))
    target = env.state.occupancy_grids[0]
    extent = (0, env.resolution, 0, env.resolution)
    segments = []
    hits = []
    for ray in range(1, env.max_rays + 1):
        # Choose each ray from the evidence that the earlier rays revealed.
        grids = np.concatenate(
            [observation[key] for key in actor.observation_keys], axis=1
        )
        obs = torch.as_tensor(grids, dtype=torch.float32, device=device)
        angles = actor(obs).sample().remainder(tau).cpu().numpy()
        action = env.action_mapper.from_angles(angles)
        segment, hit = visible_ray(env.action_mapper.to_rays(action), target)
        segments.append(segment)
        if hit:
            hits.append(segment[1])
        observation, _, _, _, _ = env.step(action)

        if ray % 4 == 0:
            ax = axes[ray // 4 - 1]
            prediction = observation["predictions"][0, 0]
            ax.imshow(
                prediction.T,
                cmap="viridis",
                vmin=0,
                vmax=1,
                origin="lower",
                extent=extent,
            )
            # The axes clip the ray at the grid boundary. Earlier rays stay
            # visible but faint, so the latest four can be read at a glance.
            ax.add_collection(
                LineCollection(
                    segments[:-4], colors=OLD_RAY_COLOR, linewidths=0.8, alpha=0.4
                ),
                autolim=False,
            )
            ax.add_collection(
                LineCollection(segments[-4:], colors=NEW_RAY_COLOR, linewidths=1.3),
                autolim=False,
            )
            if hits:
                ax.scatter(
                    *np.asarray(hits).T,
                    s=12,
                    c="white",
                    edgecolors="#241533",
                    linewidths=0.65,
                    zorder=3,
                )
            occupied = prediction > 0.5
            union = np.count_nonzero(occupied | target)
            iou = np.count_nonzero(occupied & target) / union if union else 0.0
            ax.set_xlabel(f"IoU {iou:.2f}", fontsize=9)

    # Same orientation and intensity scale as the prediction columns.
    axes[-1].imshow(target.T, cmap="viridis", vmin=0, vmax=1, origin="lower")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ppo.yaml"))
    actor_source = parser.add_mutually_exclusive_group(required=True)
    actor_source.add_argument(
        "--run-name", help="Run directory name in models/ppo_custom."
    )
    actor_source.add_argument("--actor-path", type=Path)
    parser.add_argument("--grids-path", type=Path)
    parser.add_argument(
        "--unet-path",
        "--unet-checkpoint-path",
        type=Path,
    )
    parser.add_argument("--max-rays", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = TrainConfig.from_file(args.config)
    if config.ppo is None:
        parser.error("The training config must specify PPO actor observation keys.")
    max_rays = config.env.max_rays if args.max_rays is None else args.max_rays
    if max_rays < 4 or max_rays % 4:
        parser.error("--max-rays must be a positive multiple of 4.")

    device = torch.device(args.device or config.device)
    seed = config.seed if args.seed is None else args.seed
    # torch.manual_seed(seed)
    models_root = get_settings().models_root
    if args.unet_path is not None:
        unet_path = args.unet_path.expanduser().resolve()
    else:
        unet_path = config.reconstructor.model.checkpoint_path
        if unet_path is None:
            parser.error(
                "Specify a reconstruction checkpoint in the config or with --unet-path."
            )
        unet_path = models_root / unet_path.expanduser()
    config.reconstructor.model.checkpoint_path = unet_path
    actor_path = (
        args.actor_path or models_root / "ppo_custom" / args.run_name / "ppo_actor.pt"
    ).expanduser()
    grids_override = args.grids_path.expanduser() if args.grids_path else None
    selected_grids = sample_validation_grids(
        unet_path,
        config.dataset,
        grids_override,
        np.random.default_rng(),
    )

    resolution = config.dataset.resolution
    reconstructor, _ = ReconstructorManager(config.reconstructor).build()
    env = TactexEnv(
        num_envs=1,
        dataset=np.stack([grids[index] for _, index, grids in selected_grids]),
        reconstruction_model=reconstructor.to(device),
        max_rays=max_rays,
        reward_function=RewardManager(config.reward).build(),
        action_mapper=ActionManager(config.action).build(resolution=resolution),
        observation_mapper=ObservationMapper(resolution),
        resolution=resolution,
    )
    checkpoint = torch.load(actor_path, map_location="cpu", weights_only=True)
    actor = ActorNetwork(
        env.single_observation_space, config.ppo.actor_observation_keys
    )
    actor.load_state_dict(checkpoint["model_state_dict"])
    actor.to(device).eval()

    columns = max_rays // 4 + 1
    rows = len(selected_grids)
    figure = Figure(figsize=(2.25 * columns, 2.25 * rows), layout="constrained")
    axes = figure.subplots(nrows=rows, ncols=columns)
    for row, (category, index, _) in enumerate(selected_grids):
        draw_predictions(axes[row], env, actor, device, grid_index=row)
        axes[row, 0].set_ylabel(f"{category}\nGrid {index}")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    env.close()

    for column, rays in enumerate(range(4, max_rays + 1, 4)):
        axes[0, column].set_title(f"After {rays} rays")
    axes[0, -1].set_title("Ground truth")
    figure.legend(
        handles=[
            Line2D([], [], color=NEW_RAY_COLOR, label="Latest four rays"),
            Line2D([], [], color=OLD_RAY_COLOR, label="Earlier rays"),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markerfacecolor="white",
                markeredgecolor="#241533",
                label="First contact",
            ),
        ],
        loc="outside upper center",
        ncols=3,
        facecolor="#273343",
        labelcolor="white",
        framealpha=1,
    )
    figure.colorbar(
        axes[0, 0].images[0],
        ax=axes[:, :-1],
        location="bottom",
        shrink=0.55,
        label="Predicted occupancy probability",
    )

    for number in count(1):
        output = actor_path.parent / f"ppo_progression_{number:03d}.png"
        try:
            file = output.open("xb")
        except FileExistsError:
            continue
        with file:
            figure.savefig(file, format="png", dpi=160)
        break
    grids_drawn = [(category, index) for category, index, _ in selected_grids]
    print(f"Saved {output} (validation grids: {grids_drawn})")


if __name__ == "__main__":
    main()
