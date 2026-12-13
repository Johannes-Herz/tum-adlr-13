"""Plots for comparing ray selection policies on a shared set of grids."""

from typing import NamedTuple

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from tactex.sensing.raycasting import rays_from_angles


class PolicyResult(NamedTuple):
    iou: np.ndarray  # (grids, rays)
    angles: np.ndarray  # (grids, rays, 2), degrees
    contacts: np.ndarray  # (examples, rays, 2)
    snapshots: dict[int, np.ndarray]  # ray count -> predictions for the examples


def grid_iou(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Threshold at 0.5, as in PPO training, and score each grid separately."""
    occupied = prediction > 0.5
    intersection = (occupied & target).sum(axis=(-2, -1))
    union = (occupied | target).sum(axis=(-2, -1))
    return intersection / np.maximum(union, 1)


def plot_iou(
    results: dict[str, PolicyResult], objects: np.ndarray, seed: int
) -> Figure:
    """Bootstrap whole objects together, preserving the per-grid mean."""
    _, groups, sizes = np.unique(objects, return_inverse=True, return_counts=True)
    n = len(sizes)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=1000)
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for name, result in results.items():
        scores = result.iou
        rays = np.arange(1, scores.shape[1] + 1)
        (line,) = ax.plot(rays, scores.mean(axis=0), "o-", ms=4, label=name)
        if n > 1:
            totals = np.zeros((n, len(rays)))
            np.add.at(totals, groups, scores)
            means = (draws @ totals) / (draws @ sizes)[:, None]
            low, high = np.percentile(means, [2.5, 97.5], axis=0)
            ax.fill_between(rays, low, high, color=line.get_color(), alpha=0.15)

    title = (
        f"{n} objects · 95% bootstrap CI" if n > 1 else "One object · CI unavailable"
    )
    ax.set(title=title, xlabel="Number of rays", ylabel="Mean IoU", ylim=(0, None))
    ax.set_xticks(rays[:: max(1, len(rays) // 20)])
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def plot_angles(results: dict[str, PolicyResult]) -> Figure:
    """Count start/end pairs in 10° bins on a shared logarithmic scale."""
    maps = {}
    for name, result in results.items():
        angles = result.angles.reshape(-1, 2).round(3) % 360
        maps[name] = np.histogram2d(*angles.T, bins=36, range=((0, 360), (0, 360)))[0]
    norm = LogNorm(vmin=1, vmax=max(2, max(h.max() for h in maps.values())))
    fig = Figure(figsize=(3 * len(maps), 4), layout="constrained")
    axes = fig.subplots(1, len(maps), sharex=True, sharey=True, squeeze=False)[0]
    ticks = [0, 90, 180, 270, 360]
    for ax, (name, counts) in zip(axes, maps.items(), strict=True):
        image = ax.imshow(
            counts.T,
            origin="lower",
            extent=(0, 360, 0, 360),
            cmap="viridis",
            norm=norm,
            interpolation="nearest",
        )
        ax.set(title=name, xlabel="Start angle (°)", xticks=ticks, yticks=ticks)
    axes[0].set_ylabel("End angle (°)")
    fig.colorbar(
        image, ax=axes, location="bottom", shrink=0.5, label="Rays per 10° × 10° bin"
    )
    return fig


def plot_reconstruction_row(axes, target, snapshots, angles, contacts):
    """Show one grid over time, ending each ray at its first contact."""
    size = target.shape[-1]
    style = {
        "origin": "lower",
        "extent": (0, size, 0, size),
        "cmap": "viridis",
        "vmin": 0,
        "vmax": 1,
    }
    axes[-1].imshow(target.T, **style)
    rays = rays_from_angles(np.deg2rad(angles[None]), size)[0]
    hit = contacts[:, 0] >= 0
    rays[hit, 1] = contacts[hit] + 0.5
    previous = 0
    for ax, (step, prediction) in zip(axes[:-1], snapshots.items(), strict=True):
        image = ax.imshow(prediction.T, **style)
        old = LineCollection(rays[:previous], colors="#cdf5ff", lw=0.8, alpha=0.45)
        new = LineCollection(rays[previous:step], colors="#ff69a8", lw=1.3)
        ax.add_collection(old, autolim=False)
        ax.add_collection(new, autolim=False)
        points = rays[:step][hit[:step], 1]
        markers = ax.scatter(
            *points.T, s=12, c="white", edgecolors="#241533", lw=0.65, zorder=3
        )
        ax.set_xlabel(f"IoU {grid_iou(prediction, target):.2f}", fontsize=9)
        previous = step
    return image, [new, old, markers]


def ray_legend(fig: Figure, handles, latest: str, loc: str) -> None:
    fig.legend(
        handles,
        [latest, "Earlier rays", "First contact"],
        loc=loc,
        ncols=3,
        facecolor="#273343",
        labelcolor="white",
        framealpha=1,
    )


def plot_comparison(
    results: dict[str, PolicyResult],
    examples: np.ndarray,
    targets: np.ndarray,
    labels: list[str],
) -> Figure:
    """Show the same grids at the same ray counts for every policy."""
    steps = list(next(iter(results.values())).snapshots)
    cols = len(steps) + 1
    fig = Figure(
        figsize=(2 * cols * len(examples), 2.2 * len(results) + 1), layout="constrained"
    )
    panels = fig.subfigures(1, len(examples), squeeze=False)[0]
    for k, panel in enumerate(panels):
        panel.suptitle(labels[k])
        axes = panel.subplots(
            len(results), cols, squeeze=False, subplot_kw={"xticks": [], "yticks": []}
        )
        for row, (name, result) in enumerate(results.items()):
            axes[row, 0].set_ylabel(name)
            _, handles = plot_reconstruction_row(
                axes[row],
                targets[k],
                {s: pred[k] for s, pred in result.snapshots.items()},
                result.angles[examples[k]],
                result.contacts[k],
            )
        for ax, step in zip(axes[0, :-1], steps, strict=True):
            ax.set_title(f"{step} rays")
        axes[0, -1].set_title("Ground truth")
    ray_legend(fig, handles, "New rays", "outside lower center")
    return fig
