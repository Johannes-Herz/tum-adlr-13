"""Compare PPO and five baselines on a shared, balanced sample of validation grids."""

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from ppo_episode import build_validation_env

from tactex.data.split import get_dataset_path, load_split_indices
from tactex.rl.config import TrainConfig
from tactex.rl.custom_ppo.networks import ActorNetwork
from tactex.rl.custom_ppo.utils import actor_checkpoint
from tactex.rl.metrics import grid_iou
from tactex.rl.policy import (
    RandomPolicy,
    RandomRadialPolicy,
    UncertaintyGreedyPolicy,
    UniformRadialPolicy,
    VanDerCorputRadialPolicy,
)
from tactex.settings import get_settings

COLORS = {
    "PPO": "#004cff",
    "Uncertainty Greedy": "#e00054",
    "Van der Corput": "#00964f",
    "Uniform Radial": "#ff7700",
    "Random Radial": "#8420ce",
    "Random": "#26384c",
}
INK = "#15233b"
COUNT = 300


def sample_grids(dataset, seed):
    """Sample across the full validation split before any training-time limits."""
    rng = np.random.default_rng(seed)
    names = [dataset.name] if isinstance(dataset.name, str) else dataset.name
    grids, objects, ids = [], [], []
    for i, name in enumerate(names):
        path, metadata = get_dataset_path({**dataset.model_dump(), "category": name})
        val = load_split_indices(path.with_name("split_indices.npz"))["val"]
        count = COUNT // len(names) + (i < COUNT % len(names))
        selected = rng.choice(val, size=count, replace=False)
        grids.append(np.load(path, mmap_mode="r")[selected])
        objects.extend(
            f"{name}/{j}" for j in selected // metadata["samples_per_object"]
        )
        ids.extend(f"{name}/{j}" for j in selected)
    return np.concatenate(grids), np.array(objects), np.array(ids)


@torch.inference_mode()
def evaluate(cfg, grids, path):
    batch = 50
    env, device = build_validation_env(cfg, grids, num_envs=batch)
    try:
        actor = ActorNetwork(
            env.single_observation_space, cfg.ppo.actor_observation_keys
        )
        actor.load_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
        actor.to(device).eval()
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        mapper = env.action_mapper
        steps = env.max_rays
        policies = {
            "PPO": None,
            "Uncertainty Greedy": UncertaintyGreedyPolicy(mapper),
            "Van der Corput": VanDerCorputRadialPolicy(mapper, steps),
            "Uniform Radial": UniformRadialPolicy(mapper, steps),
            "Random Radial": RandomRadialPolicy(mapper, steps),
            "Random": RandomPolicy(mapper),
        }
        results = {}
        for name, policy in policies.items():
            scores = np.empty((len(grids), steps))
            if policy is not None:
                policy.action_space.seed(cfg.seed)
            for start in range(0, len(grids), batch):
                indices = np.arange(start, start + batch)
                obs, _ = env.reset(indices=indices, seed=cfg.seed)
                # RandomRadialPolicy otherwise broadcasts one sweep to the full batch.
                if isinstance(policy, RandomRadialPolicy):
                    sweeps = [RandomRadialPolicy(mapper, steps) for _ in indices]
                elif policy is not None:
                    policy.reset()
                for step in range(steps):
                    if policy is None:
                        angles = actor.predict_angles(actor.prepare(obs, device))
                        action = mapper.from_angles(angles.cpu().numpy())
                    elif isinstance(policy, RandomRadialPolicy):
                        action = np.concatenate(
                            [
                                sweep.act(
                                    {
                                        key: value[j : j + 1]
                                        for key, value in obs.items()
                                    }
                                )
                                for j, sweep in enumerate(sweeps)
                            ]
                        )
                    else:
                        action = policy.act(obs)
                    obs, *_ = env.step(action)
                    scores[indices, step] = grid_iou(
                        obs["predictions"][:, 0], env.state.occupancy_grids
                    )
            results[name] = scores
            print(name, scores[:, -1].mean(), flush=True)
        return results
    finally:
        env.close()


def plot(results, objects, seed):
    """Resample whole objects within categories, sharing draws across policies."""
    rng = np.random.default_rng(seed)
    draws = np.zeros((2000, len(objects)), dtype=np.int16)
    categories = np.array([x.split("/")[0] for x in objects])
    for category in np.unique(categories):
        mask = categories == category
        unique, groups = np.unique(objects[mask], return_inverse=True)
        n = len(unique)
        draws[:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=len(draws))[
            :, groups
        ]
    weights = draws / draws.sum(axis=1, keepdims=True)
    fig = Figure(figsize=(13.4, 4.75), facecolor="#f7f9fc")
    ax = fig.add_axes([0.078, 0.15, 0.904, 0.65], facecolor="none")
    fig.text(
        0.017, 0.903, "Reconstruction by policy", fontsize=25, weight="bold", color=INK
    )
    fig.text(
        0.017,
        0.833,
        f"{len(objects)} validation grids · 95% bootstrap CI",
        fontsize=16,
        color="#506480",
    )
    for name, scores in results.items():
        rays = np.arange(1, scores.shape[1] + 1)
        low, high = np.percentile(weights @ scores, [2.5, 97.5], axis=0)
        color = COLORS[name]
        ax.fill_between(rays, low, high, color=color, alpha=0.12, linewidth=0)
        # Alternate markers where the two policies follow nearly identical curves.
        marker, spacing = {
            "PPO": ("o", 1),
            "Uncertainty Greedy": ("D", (0, 2)),
            "Van der Corput": ("s", (1, 2)),
        }.get(name, (None, 1))
        ax.plot(
            rays,
            scores.mean(axis=0),
            label=f"{name}  {scores[:, -1].mean():.3f}",
            color=color,
            lw=3.2 if name == "PPO" else 2.7,
            marker=marker,
            markevery=spacing,
            ms=5,
            zorder=5 if marker else 3,
        )
    ax.set_xticks(rays)
    ax.margins(x=0.008, y=0.035)
    ax.set_xlabel("Number of rays", fontsize=17, weight="bold", color=INK, labelpad=4)
    ax.set_ylabel("Mean IoU", fontsize=17, weight="bold", color=INK, labelpad=6)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=INK, labelsize=14, length=0, pad=5)
    ax.grid(axis="y", color="#d5deeb")
    ax.set_axisbelow(True)
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 1),
        ncol=3,
        fontsize=13,
        frameon=False,
        labelcolor=INK,
        columnspacing=0.85,
        handlelength=1.45,
        handletextpad=0.5,
    )
    return fig


def main():
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=settings.config_root / "ppo.yaml"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = TrainConfig.from_file(args.config)
    if not cfg.visualization_run_name or not cfg.ppo:
        parser.error("Set visualization_run_name and ppo in the config.")
    path = actor_checkpoint(
        settings.models_root / "ppo_custom" / cfg.visualization_run_name
    )
    grids, objects, ids = sample_grids(cfg.dataset, cfg.seed)
    results = evaluate(cfg, grids, path)
    output = args.output or path.parent / f"policy_iou_val_{COUNT}_seed_{cfg.seed}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output.with_suffix(".npz"), objects=objects, grid_ids=ids, **results
    )
    plot(results, objects, cfg.seed).savefig(output, dpi=200)
    print(output)


if __name__ == "__main__":
    main()
