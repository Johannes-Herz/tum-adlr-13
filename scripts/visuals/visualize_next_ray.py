"""Overlay the last ray that hit the object on the preceding prediction."""

import numpy as np
from matplotlib.figure import Figure
from ppo_episode import load_episode
from visualize_ppo_rays import INK, ORANGE, OUTLINE

from tactex.sensing.raycasting import rays_from_angles


def main():
    state, snapshots, _, _, run, output = load_episode(__doc__)
    hits = np.flatnonzero(state.ray_contact_points[0, :, 0] >= 0)
    step = int(hits[-1]) if hits.size else len(snapshots) - 2
    pred = snapshots[step]
    size = pred.shape[0]
    angles = np.deg2rad(state.ray_angles_deg[:, step : step + 1])
    ray = rays_from_angles(angles, size)[0, 0]

    fig = Figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(pred.T, origin="lower", extent=(0, size, 0, size),
              cmap="coolwarm", interpolation="nearest", vmin=0, vmax=1)
    ax.set_autoscale_on(False)
    if hits.size:
        ray[1] = state.ray_contact_points[0, step] + 0.5
        ax.scatter(*ray[1], s=60, color=ORANGE, edgecolors=INK, zorder=3)
    ax.plot(*ray.T, color=ORANGE, lw=2.4, path_effects=OUTLINE)
    ax.set_axis_off()
    path = output or run / "next_ray.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=256)
    print(f"Ray {step + 1}: {path}")


if __name__ == "__main__":
    main()
