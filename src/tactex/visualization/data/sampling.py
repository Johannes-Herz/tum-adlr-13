import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from tactex.sensing.raycasting import rays_from_angles
from tactex.sensing.raycasting_optimized import cast_rays_dda, sample_aimed_angles
from tactex.visualization.data.grid import draw_occupancy
from tactex.visualization.themes import get_theme


def plot_ray_sampling(
    grid: np.ndarray,
    random_fractions: tuple[float, ...] = (1.0, 0.2, 0.0),
    num_rays: int = 20,
    num_samples: int = 1000,
    seed: int = 0,
) -> Figure:
    """Compare how well differently sampled rays hit one shape, one column per setting.

    Args:
        grid: Occupancy grid of shape (H, H), indexed [x, y].
        random_fractions: Shares of fully random rays to compare. The other rays are
            aimed at the grid, see `sample_aimed_angles`.
        num_rays: Number of rays to draw per column.
        num_samples: Number of rays used for the hit rates in the titles.
        seed: Seed for the rays.

    Returns:
        The figure. Notebooks display it if it is the last expression of a cell.
    """
    if not 1 <= num_rays <= num_samples:
        raise ValueError(f"Need 1 <= num_rays <= num_samples, got {num_rays}.")
    theme = get_theme()
    resolution: int = len(grid)
    center: float = resolution / 2 - 0.5  # cell i is drawn centered on i
    radius: float = resolution / 2 * np.sqrt(2)

    cols: int = len(random_fractions)
    fig = Figure(figsize=(3.4 * cols, 4.2), layout="constrained")
    for ax, fraction in zip(fig.subplots(1, cols, squeeze=False)[0], random_fractions):
        angles = sample_aimed_angles(
            num_samples, resolution, np.random.default_rng(seed), fraction
        )
        rays = rays_from_angles(angles, resolution)
        # One grid per ray, so that each ray has its own contact.
        grids = np.broadcast_to(grid.astype(bool), (num_samples, *grid.shape))
        occupied = cast_rays_dda(grids, rays[:, None])[:, 0]
        hit = occupied.any(axis=(1, 2))

        draw_occupancy(ax, grid)
        contacts = np.argwhere(occupied[:num_rays])  # (ray, x, y)
        lines = rays[:num_rays] - 0.5
        lines[contacts[:, 0], 1] = contacts[:, 1:]  # rays stop at their contact
        ax.add_collection(LineCollection(lines, colors=theme.ray, lw=1, alpha=0.6))
        ax.scatter(
            *contacts[:, 1:].T,
            s=24,
            color=theme.contact,
            edgecolors=theme.background,
            zorder=3,
        )

        outline = {"fill": False, "edgecolor": theme.muted}
        ax.add_patch(Rectangle((-0.5, -0.5), resolution, resolution, **outline))
        ax.add_patch(Circle((center, center), radius, **outline))
        limits = (center - 1.03 * radius, center + 1.03 * radius)
        ax.set(xlim=limits, ylim=limits)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{1 - fraction:.0%} aimed\n{hit.mean():.0%} of rays hit")
    return fig
