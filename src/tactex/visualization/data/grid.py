from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage

from tactex.configs.data import DataConfig
from tactex.data.datasets import build_dataset
from tactex.visualization.themes import get_theme

# Readable row labels for ShapeNet category ids; other datasets keep their own name.
CATEGORY_NAMES: dict[str, str] = {
    "02691156": "airplane",
    "02773838": "bag",
    "02828884": "bench",
    "03001627": "chair",
    "03325088": "faucet",
    "03467517": "guitar",
    "03593526": "jar",
    "03624134": "knife",
    "03636649": "lamp",
    "03797390": "mug",
    "03928116": "piano",
    "03948459": "pistol",
    "04099429": "rocket",
    "04225987": "skateboard",
}


def draw_occupancy(ax: Axes, grid: np.ndarray) -> AxesImage:
    """Draw one occupancy grid of shape (H, W), indexed [x, y], into existing axes.

    To show another grid later, e.g. in an animation, call `set_data(grid.T)` on the
    returned image.
    """
    theme = get_theme()
    image: AxesImage = ax.imshow(
        grid.astype(bool).T,
        origin="lower",
        cmap=theme.shape_cmap,
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_color(theme.unknown)
    return image


def plot_occupancy(
    grids: np.ndarray, labels: Sequence[str] | None = None, cols: int = 6
) -> Figure:
    """Show all given occupancy grids as a gallery.

    Args:
        grids: Array of shape (N, H, W), or (H, W) for a single grid.
        labels: Optional text below each grid.
        cols: Maximum number of columns.

    Returns:
        The figure. Notebooks display it if it is the last expression of a cell.
    """
    if grids.ndim == 2:
        grids = grids[None]
    if grids.ndim != 3 or len(grids) == 0:
        raise ValueError(f"Expected grids of shape (N, H, W), got {grids.shape}.")
    if labels is not None and len(labels) != len(grids):
        raise ValueError(f"Got {len(labels)} labels for {len(grids)} grids.")

    cols = min(cols, len(grids))
    rows: int = -(-len(grids) // cols)
    fig = Figure(figsize=(1.9 * cols, 2.1 * rows), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False).flat
    for i, grid in enumerate(grids):
        draw_occupancy(axes[i], grid)
        if labels is not None:
            axes[i].set_xlabel(labels[i])
    for ax in axes[len(grids) :]:
        ax.axis("off")
    return fig


def plot_datasets(
    config: DataConfig, k: int = 8, split: Literal["train", "val", "test"] = "test"
) -> Figure:
    """Show k shapes of every dataset in a data config, one row per dataset.

    The shapes are the first k of each split in the fixed shuffled order of
    `OccupancyGridDataset`, so the same config always gives the same figure.

    Args:
        config: Data config, e.g. the `data` section of a training config.
        k: Number of shapes per dataset. Smaller datasets leave cells empty.
        split: Split to take the shapes from.

    Returns:
        The figure. Notebooks display it if it is the last expression of a cell.
    """
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")
    names: list[str] = config.label.split("+")
    # Only a few shapes are needed, so do not load whole files.
    config = config.model_copy(update={"in_memory": False})
    datasets = build_dataset(config, split).datasets

    fig = Figure(figsize=(1.1 * k + 1.2, 1.1 * len(datasets)), layout="constrained")
    axes = fig.subplots(len(datasets), k, squeeze=False)
    for row, name, dataset in zip(axes, names, datasets, strict=True):
        for i, ax in enumerate(row):
            if i < len(dataset):
                draw_occupancy(ax, dataset[i])
            else:
                ax.axis("off")
        row[0].set_ylabel(
            CATEGORY_NAMES.get(name, name), rotation=0, ha="right", va="center"
        )
    return fig


def _infer_grid_type(grids: np.ndarray) -> Literal["occupancy", "probability", "sdf"]:
    if grids.dtype in (np.bool_, np.int8):
        return "occupancy"
    if (
        np.issubdtype(grids.dtype, np.floating)
        and grids.min() >= 0.0
        and grids.max() <= 1.0
    ):
        return "probability"
    return "sdf"


def show(grids: np.ndarray, k: int, rng: np.random.Generator, cols: int = 3) -> Figure:
    """Plot k randomly chosen grids as occupancy, probability, or SDF images.

    Grids are sampled without replacement and shown on [-1, 1]^2 with the
    origin at the lower left. The boundary is drawn as a contour: the 0-level
    set for SDFs and the 0.5-level set for occupancy and probability grids.

    The plot type is inferred from all given grids: bool or int8 grids are
    shown as occupancy, float grids within [0, 1] as probabilities, and all
    others as SDFs on a symmetric range [-m, m], where m is the largest
    absolute value among the sampled grids. Probability and SDF plots get one
    shared colorbar. Colors come from the active theme.

    Args:
        grids: Array of shape (N, H, W) holding occupancy, probability, or
            SDF grids, indexed [x, y].
        k: Number of grids to show. Clipped to N if larger.
        rng: Random number generator used to choose which grids to show.
        cols: Number of subplot columns. Rows are ceil(k / cols), and
            unused axes are hidden.

    Returns:
        The figure, after displaying it with plt.show(). In notebooks, assign it
        (`fig = show(...)`) to avoid displaying it twice.
    """
    theme = get_theme()
    k: int = min(k, len(grids))
    indices: np.ndarray = rng.choice(len(grids), size=k, replace=False)
    samples: np.ndarray = grids[indices]

    rows: int = int(np.ceil(k / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    style = {"origin": "lower", "extent": (-1, 1, -1, 1), "interpolation": "nearest"}

    grid_type: Literal["occupancy", "probability", "sdf"] = _infer_grid_type(
        grids=grids
    )
    if grid_type == "occupancy":
        image_style = {"cmap": theme.shape_cmap, "vmin": 0, "vmax": 1}
        level, colorbar_label = 0.5, None
    elif grid_type == "probability":
        image_style = {"cmap": theme.probability, "vmin": 0.0, "vmax": 1.0}
        level, colorbar_label = 0.5, "occupancy probability"
    elif grid_type == "sdf":
        m: float = float(np.abs(samples).max())
        image_style = {"cmap": theme.sdf, "vmin": -m, "vmax": m}
        level, colorbar_label = 0.0, "signed distance"

    for ax, grid in zip(axs.flatten(), samples):
        values: np.ndarray = grid.astype(float).T  # imshow expects [y, x]
        im = ax.imshow(values, **image_style, **style)
        ax.contour(
            values,
            levels=[level],
            colors=theme.accent,
            linewidths=1.5,
            origin="lower",
            extent=(-1, 1, -1, 1),
        )
        ax.set_aspect("equal")

    if colorbar_label is not None:
        fig.colorbar(im, ax=axs, shrink=0.8, label=colorbar_label)

    for ax in axs.flatten()[k:]:
        ax.axis("off")
    plt.show()
    return fig
