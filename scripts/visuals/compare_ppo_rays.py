"""Compare two saved PPO actors on the same validation grid."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from ppo_episode import build_validation_env, rollout
from visualize_ppo_rays import INK, draw_row

from tactex.rl.config import TrainConfig
from tactex.rl.custom_ppo.networks import ActorNetwork
from tactex.rl.custom_ppo.utils import actor_checkpoint
from tactex.rl.manager import DatasetManager
from tactex.settings import get_settings

RUN_PREFIX = "custom_ppo_ppo_['03797390', '04225987']_res64_20261214_"
RUNS = (("1905", "relative.angle"), ("1758", "absolute.angle"))
STEPS = (4, 12, 20)


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=97)
    parser.add_argument("--seed", type=int, default=5801)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = TrainConfig.from_file(settings.config_root / "ppo.yaml")
    cfg.env.max_rays = max(STEPS)
    dataset = DatasetManager(cfg.dataset).build(split="val")
    if not 0 <= args.index < len(dataset):
        parser.error("Index outside validation split")
    root = settings.models_root / "ppo_custom"
    fig = Figure(figsize=(12.45, 7.45), facecolor="#f7f9fc")
    axes = fig.subplots(2, 4, subplot_kw={"xticks": [], "yticks": []})
    fig.subplots_adjust(
        left=0.013, right=0.987, bottom=0.065, top=0.936, wspace=0.058, hspace=0.23
    )
    for row, (time, action) in enumerate(RUNS):
        cfg.action.type = action
        env, device = build_validation_env(cfg, dataset)
        try:
            path = actor_checkpoint(root / (RUN_PREFIX + time))
            actor = ActorNetwork(
                env.single_observation_space, cfg.ppo.actor_observation_keys
            )
            actor.load_checkpoint(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            torch.manual_seed(args.seed)
            predictions = rollout(env, actor.to(device).eval(), device, args.index)
            if row == 0:
                target = env.state.occupancy_grids.copy()
            else:
                np.testing.assert_array_equal(target, env.state.occupancy_grids)
            image, handles = draw_row(
                axes[row],
                env.state,
                {k: predictions[k] for k in STEPS},
                show_target=row == 0,
            )
        finally:
            env.close()

    panel = axes[1, 3]
    panel.set_axis_off()
    panel.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.68),
        frameon=False,
        prop={"size": 17, "weight": "bold"},
        labelcolor=INK,
        markerscale=1.5,
        handlelength=1.45,
        labelspacing=0.8,
    )
    bar = fig.colorbar(
        image,
        cax=panel.inset_axes([0.035, 0.17, 0.93, 0.065]),
        orientation="horizontal",
        ticks=[0, 1],
    )
    bar.set_ticklabels(["0 · Free", "1 · Occupied"], weight="bold")
    bar.ax.get_xticklabels()[0].set_ha("left")
    bar.ax.get_xticklabels()[-1].set_ha("right")
    bar.ax.tick_params(length=0, colors=INK, labelsize=14, pad=6)
    bar.outline.set_visible(False)
    output = (
        args.output or root / f"ppo_1905_vs_1758_val_{args.index}_seed_{args.seed}.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(output)


if __name__ == "__main__":
    main()
