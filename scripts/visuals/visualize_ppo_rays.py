"""Render a single validation episode using the actor selected in configs/ppo.yaml."""

import matplotlib.patheffects as effects
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from ppo_episode import load_episode

from tactex.rl.custom_ppo.utils import grid_iou
from tactex.sensing.raycasting import rays_from_angles

INTERVAL = 4
INK = "#15233b"
ORANGE = "#7ef903"
OUTLINE = [effects.withStroke(linewidth=4.1, foreground=INK)]


def draw_row(axes, state, snapshots, *, show_target=True):
    target = state.occupancy_grids[0]
    size = target.shape[-1]
    rays = rays_from_angles(np.deg2rad(state.ray_angles_deg[:1]), size)[0]
    contacts = state.ray_contact_points[0]
    hit = contacts[:, 0] >= 0
    rays[hit, 1] = contacts[hit] + 0.5

    style = {
        "cmap": "coolwarm",
        "origin": "lower",
        "extent": (0, size, 0, size),
        "interpolation": "nearest",
        "vmin": 0,
        "vmax": 1,
    }
    for ax in axes:
        ax.set_frame_on(False)
    if show_target:
        axes[-1].imshow(target.T, **style)
        axes[-1].set_title("Ground truth", weight="bold", color=INK, fontsize=19)
    previous = 0
    for ax, (step, pred) in zip(axes[:-1], snapshots.items(), strict=True):
        image = ax.imshow(pred.T, **style)
        if show_target:
            ax.set_title(f"{step} rays", weight="bold", color=INK, fontsize=19)
        ax.set_xlabel(
            f"IoU  {grid_iou(pred, target):.3f}",
            color=INK,
            weight="bold",
            fontsize=18,
            labelpad=8,
        )
        ax.add_collection(
            LineCollection(rays[:previous], colors="white", lw=1, alpha=0.52),
            autolim=False,
        )
        ax.add_collection(
            LineCollection(
                rays[previous:step], colors=ORANGE, lw=2.4, path_effects=OUTLINE
            ),
            autolim=False,
        )
        for start, end, area, color in [
            (0, previous, 19, "white"),
            (previous, step, 42, ORANGE),
        ]:
            points = rays[start:end][hit[start:end], 1]
            ax.scatter(
                *points.T,
                s=area,
                facecolors=color,
                edgecolors=INK,
                linewidths=1.25,
                zorder=4,
            )

        previous = step

    handles = [
        Line2D([], [], color=ORANGE, lw=2.4, path_effects=OUTLINE, label="New rays"),
        Line2D([], [], color="#9daec5", lw=1.4, label="Earlier rays"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=INK,
            label="First contact",
        ),
    ]
    return image, handles


def plot_episode(state, snapshots, index):
    count = len(snapshots) + 1
    # Use inches to keep square panels and fixed legend spacing for any ray count.
    side, gap, left, bottom = 2.2, 0.13, 0.16, 0.46
    bar_x = left + count * (side + gap) + 0.09
    width, height = bar_x + 5.42, side + 1.29
    fig = Figure(figsize=(width, height), facecolor="#f7f9fc")
    axes = [
        fig.add_axes(
            [
                (left + i * (side + gap)) / width,
                bottom / height,
                side / width,
                side / height,
            ],
            xticks=[],
            yticks=[],
        )
        for i in range(count)
    ]
    title = HPacker(
        align="baseline",
        pad=0,
        sep=9,
        children=[
            TextArea(
                "PPO reconstruction",
                textprops={"weight": "bold", "fontsize": 25, "color": INK},
            ),
            TextArea(
                f"- Validation grid {index}",
                textprops={"weight": "normal", "fontsize": 21, "color": "#747b86"},
            ),
        ],
    )
    fig.add_artist(
        AnchoredOffsetbox(
            loc="upper left",
            child=title,
            pad=0,
            borderpad=0,
            bbox_to_anchor=(left / width, 0.98),
            bbox_transform=fig.transFigure,
            frameon=False,
        )
    )
    image, handles = draw_row(axes, state, snapshots)
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=((bar_x + 2.68) / width, (bottom + side / 2) / height),
        frameon=False,
        borderaxespad=0,
        borderpad=0,
        handlelength=1.5,
        handletextpad=0.6,
        labelspacing=1.05,
        markerscale=1.5,
        prop={"size": 19, "weight": "bold"},
        labelcolor=INK,
    )
    bar = fig.colorbar(
        image,
        cax=fig.add_axes([bar_x / width, bottom / height, 0.15 / width, side / height]),
        orientation="vertical",
        ticks=[0, 0.5, 1],
    )
    bar.set_ticklabels(["0 · Free", "0.5 · Uncertain", "1 · Occupied"], weight="bold")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, colors=INK, labelsize=17, pad=7)
    return fig


def main():
    state, predictions, index, seed, directory, output = load_episode(__doc__)
    snapshots = {
        step: pred
        for step, pred in predictions.items()
        if step and (step % INTERVAL == 0 or step == state.max_steps)
    }
    fig = plot_episode(state, snapshots, index)
    output = output or directory / f"ppo_rays_val_{index}_seed_{seed}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
