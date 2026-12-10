"""Show the trained PPO actor's reconstruction progress on validation grids."""

import argparse
import json
from math import tau
from pathlib import Path

import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from tactex.rl.environment import GridEnv
from tactex.rl.networks import ActorNetwork
from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.trainer import (
    iter_grid_split,
    load_unet_checkpoint,
    make_reconstruction_callback,
)
from tactex.sensing.raycasting import cast, rays_from_angles, traverse

NEW_RAY_COLOR = "#ff69a8"
OLD_RAY_COLOR = "#cdf5ff"


def sample_validation_grids(
    unet_path: Path,
    dataset_config: dict | None,
    grids_override: Path | None,
    rng: np.random.Generator,
) -> list[tuple[str, int, np.ndarray]]:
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

        # Pick one validation projection per object before sampling four objects.
        shuffled = rng.permutation(indices)
        _, first = np.unique(shuffled // samples_per_object, return_index=True)
        candidates.extend((category, int(index), grids) for index in shuffled[first])

    if len(candidates) < 4:
        raise ValueError("The validation split must contain at least four objects.")
    return [candidates[i] for i in rng.choice(len(candidates), size=4, replace=False)]


def visible_ray(angles: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, bool]:
    # Use the same raycaster as GridEnv to find this ray's first contact,
    # including contacts on cells that an earlier ray already discovered.
    rays = rays_from_angles(angles[None, None], grid.shape[0], inscribed=True)
    traversals = traverse(rays, grid.shape[0])
    occupied = cast(grid[None], traversals, np.ones((1, 1), dtype=np.int64))[0, 0]
    contacts = np.argwhere(occupied)
    segment = rays[0, 0]
    if contacts.size:
        # Grid cells span integer boundaries. Draw the marker at the cell center.
        segment[1] = contacts[0] + 0.5
    return segment, bool(contacts.size)


@torch.inference_mode()
def draw_predictions(
    axes: np.ndarray,
    env: GridEnv,
    actor: ActorNetwork,
    device: torch.device,
) -> None:
    observation, _ = env.reset()
    extent = (0, env.grid_size, 0, env.grid_size)
    segments = []
    hits = []
    for ray in range(1, env.max_rays + 1):
        # Choose each ray from the evidence that the earlier rays revealed.
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device)
        action = actor(obs.unsqueeze(0)).sample()[0].remainder(tau)
        angles = action.cpu().numpy()
        segment, hit = visible_ray(angles, env.gt_grid)
        segments.append(segment)
        if hit:
            hits.append(segment[1])
        observation, _, _, _, info = env.step(angles)

        if ray % 4 == 0:
            ax = axes[ray // 4 - 1]
            ax.imshow(
                env.prediction.T,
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
            ax.set_xlabel(f"IoU {info['iou']:.2f}", fontsize=9)

    # Same orientation and intensity scale as the prediction columns.
    axes[-1].imshow(env.gt_grid.T, cmap="viridis", vmin=0, vmax=1, origin="lower")


def main() -> None:
    defaults = PPOArgs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-path", type=Path, default=Path("ppo_actor.pt"))
    parser.add_argument("--grids-path", type=Path, default=defaults.grids_path)
    parser.add_argument(
        "--unet-path",
        "--unet-checkpoint-path",
        type=Path,
        default=Path(defaults.unet_path),
    )
    parser.add_argument("--output", type=Path, default=Path("ppo_progression.png"))
    parser.add_argument("--max-rays", type=int, default=defaults.max_episode_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    args = parser.parse_args()
    if args.max_rays < 4 or args.max_rays % 4:
        parser.error("--max-rays must be a positive multiple of 4.")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    unet_path = args.unet_path.expanduser()
    unet_checkpoint = load_unet_checkpoint(unet_path)
    grids_override = args.grids_path.expanduser() if args.grids_path else None
    selected_grids = sample_validation_grids(
        unet_path,
        unet_checkpoint.get("config", {}).get("dataset"),
        grids_override,
        np.random.default_rng(args.seed),
    )

    checkpoint = torch.load(
        args.actor_path.expanduser(), map_location="cpu", weights_only=True
    )
    weights = checkpoint["model_state_dict"]
    actor = ActorNetwork(in_channels=checkpoint["in_channels"])
    actor.load_state_dict(weights)
    actor.to(device).eval()

    predict_batch = make_reconstruction_callback(
        unet_path, device, checkpoint=unet_checkpoint
    )

    def predict_single(evidence: np.ndarray) -> np.ndarray:
        return predict_batch(evidence[None])[0]

    columns = args.max_rays // 4 + 1
    figure = Figure(figsize=(2.25 * columns, 9.0), layout="constrained")
    axes = figure.subplots(nrows=4, ncols=columns)
    for row, (category, index, grids) in enumerate(selected_grids):
        # A singleton dataset fixes the episode to this sampled grid.
        env = GridEnv(
            grids[index : index + 1],
            max_rays=args.max_rays,
            reconstruction=predict_single,
        )
        draw_predictions(axes[row], env, actor, device)
        env.close()
        axes[row, 0].set_ylabel(f"{category}\nGrid {index}")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    for column, rays in enumerate(range(4, args.max_rays + 1, 4)):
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

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    grids_drawn = [(category, index) for category, index, _ in selected_grids]
    print(f"Saved {output} (validation grids: {grids_drawn})")


if __name__ == "__main__":
    main()
