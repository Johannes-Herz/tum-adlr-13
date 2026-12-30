"""Export three aligned PNGs from the final observation of a PPO episode."""

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from ppo_episode import load_episode

from tactex.rl.observation import ObservationMapper


def main():
    state, _, index, _, run, output = load_episode(__doc__)
    folder = output or run / f"observations_{index}"
    folder.mkdir(parents=True, exist_ok=True)
    obs = ObservationMapper(state.traversal_grids.shape[-1]).from_state(state)
    occupied, free, _ = obs["traversal_grids"][0]
    traversal = np.where(occupied, 2, free)
    colors = ListedColormap(["#efefef", "#1f77b4", "#ff1a1a"])

    for name, grid, cmap, vmax in [
        ("traversal_grid", traversal, colors, 2),
        ("prediction", obs["predictions"][0, 0], "coolwarm", 1),
        ("uncertainty", obs["uncertainties"][0, 0], "magma", 1),
    ]:
        fig = Figure(figsize=(4, 4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(grid.T, origin="lower", interpolation="nearest",
                  cmap=cmap, vmin=0, vmax=vmax)
        ax.set_axis_off()
        fig.savefig(folder / f"{name}.png", dpi=256)
    print(folder)


if __name__ == "__main__":
    main()
