"""Animate one validation episode from the PPO run selected in configs/ppo.yaml."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image
from ppo_episode import load_episode

from tactex.rl.custom_ppo.utils import grid_iou
from tactex.sensing.raycasting import rays_from_angles

INK = "#101b30"
LIGHT = "#edf3ff"
MUTED = "#a4bad7"
LIME = "#a7ff38"
FLIGHT_FRAMES = 10


def render(
    state, predictions, index, output, *, title="PPO reconstruction", show_target=True
):
    target = state.occupancy_grids[0]
    size = len(target)
    rays = rays_from_angles(np.deg2rad(state.ray_angles_deg[:1]), size)[0]
    contacts = state.ray_contact_points[0]
    hit = contacts[:, 0] >= 0
    rays[hit, 1] = contacts[hit] + 0.5
    fig = Figure(
        figsize=(10, 6.2) if show_target else (5.1, 5.08), dpi=100, facecolor=INK
    )
    canvas = FigureCanvasAgg(fig)
    footer_y = 0.049 if show_target else 0.069
    fig.text(
        0.035,
        0.925 if show_target else 0.946,
        title,
        color=LIGHT,
        fontsize=21 if show_target else 17,
        weight="bold",
    )
    fig.text(
        0.965,
        0.93 if show_target else 0.946,
        f"Validation grid {index}",
        ha="right",
        color=MUTED,
        fontsize=13,
    )
    counter = fig.text(0.035, footer_y, "", color=LIGHT, weight="bold", fontsize=15)
    status = fig.text(
        0.5, 0.049, "", ha="center", color=LIME, fontsize=14, weight="bold"
    )
    status.set_visible(show_target)
    score = fig.text(
        0.965, footer_y, "", ha="right", color=LIGHT, fontsize=15, weight="bold"
    )
    panels = []
    grids = [("Prediction", predictions[0])]
    if show_target:
        grids.append(("Ground truth", target))
    for col, (label, grid) in enumerate(grids):
        bounds = (
            [(col + 0.04) / len(grids), 0.125, 0.92 / len(grids), 0.74]
            if show_target
            else [0.04, 0.048, 0.92, 0.89]
        )
        ax = fig.add_axes(bounds)
        ax.set_axis_off()
        if show_target:
            ax.set_title(label, color=LIGHT, fontsize=15, weight="bold", pad=2)
        image = ax.imshow(
            grid.T,
            origin="lower",
            extent=(0, size, 0, size),
            cmap="coolwarm",
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        ax.set(xlim=(-0.24 * size, 1.24 * size), ylim=(-0.24 * size, 1.24 * size))
        ax.add_patch(
            Circle(
                (size / 2, size / 2),
                size / np.sqrt(2),
                fill=False,
                color="#415777",
                lw=1,
            )
        )
        history = LineCollection([], colors=LIGHT, lw=1.1, alpha=0.46)
        ax.add_collection(history, autolim=False)
        dots = ax.scatter([], [], s=31, color="white", edgecolors=INK, zorder=3)
        (border,) = ax.plot([], [], lw=5, color=INK, zorder=4)
        (beam,) = ax.plot([], [], lw=2.8, color=LIME, zorder=5)
        (tip,) = ax.plot([], [], "o", ms=9, mfc=LIME, mec=INK, mew=1.5, zorder=6)
        panels.append((image, history, dots, border, beam, tip))

    frames, durations = [], []

    def capture(ms):
        canvas.draw()
        frame = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(colors=256, dither=Image.Dither.NONE))
        durations.append(ms)

    def update_prediction(step):
        pred = predictions[step]
        panels[0][0].set_data(pred.T)
        score.set_text(f"IoU  {grid_iou(pred, target):.3f}")

    update_prediction(0)
    counter.set_text(f"Ray 00 / {len(rays)}")
    status.set_text("Initial prediction")
    capture(50)
    for i, (start, end) in enumerate(rays):
        counter.set_text(f"Ray {i + 1:02d} / {len(rays)}")
        status.set_text("Scanning")
        for _, history, dots, *_ in panels:
            history.set_segments(rays[:i])
            dots.set_offsets(rays[:i, 1][hit[:i]])
        for t in np.linspace(0, 1, FLIGHT_FRAMES):
            point = start + t * (end - start)
            for *_, border, beam, tip in panels:
                for line in (border, beam):
                    line.set_data(*np.stack([start, point]).T)
                tip.set_data([point[0]], [point[1]])
            capture(40)
        update_prediction(i + 1)
        status.set_text("Contact" if hit[i] else "No contact")
        capture(100 if i + 1 < len(rays) else 1800)
    frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
    )


def main():
    state, predictions, index, seed, directory, output = load_episode(__doc__)
    output = output or directory / f"ppo_rays_val_{index}_seed_{seed}.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    render(state, predictions, index, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
