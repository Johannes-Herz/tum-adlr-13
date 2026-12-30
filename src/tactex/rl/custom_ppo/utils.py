from pathlib import Path

import numpy as np


def actor_checkpoint(run_dir: Path) -> Path:
    best = run_dir / "best.pt"
    return best if best.is_file() else run_dir / "ppo_actor.pt"


def grid_iou(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Threshold at 0.5, as in PPO training, and score each grid separately."""
    occupied = prediction > 0.5
    intersection = (occupied & target).sum(axis=(-2, -1))
    union = (occupied | target).sum(axis=(-2, -1))
    return intersection / np.maximum(union, 1)
