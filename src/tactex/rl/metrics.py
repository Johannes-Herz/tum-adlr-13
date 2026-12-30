"""Grid metrics and log keys for RL training and evaluation."""

from enum import StrEnum

import numpy as np

from tactex.reconstruction.metrics import MetricName

IOU_RAY_COUNTS = (5, 10)


def grid_iou(
    prediction: np.ndarray,
    target: np.ndarray,
    soft: bool = False,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute soft or hard IoU per grid. Two empty grids score one."""
    if not soft:
        prediction = (prediction > threshold).astype(np.float32)

    overlap = prediction * target
    intersection = overlap.sum(axis=(-2, -1))
    union = (prediction + target - overlap).sum(axis=(-2, -1))
    return (intersection + eps) / (union + eps)


class PPOMetric(StrEnum):
    """Scalar metrics emitted by Custom PPO."""

    ROLLOUT_IOU_MEAN = "rollout/iou_mean"
    ROLLOUT_CONTACT_HIT_RATE = "rollout/contact_hit_rate"
    ROLLOUT_FINAL_IOU_MEAN = "rollout/final_iou_mean"
    ROLLOUT_FINAL_IOU_STD = "rollout/final_iou_std"
    ROLLOUT_EPISODE_RETURN_MEAN = "rollout/episode_return_mean"
    ROLLOUT_EPISODE_RETURN_STD = "rollout/episode_return_std"
    ROLLOUT_EP_LEN_MEAN = "rollout/ep_len_mean"
    ROLLOUT_REWARD_MEAN = "rollout/reward_mean"

    TRAIN_ACTOR_LOSS = "train/actor_loss"
    TRAIN_CRITIC_LOSS = "train/critic_loss"
    TRAIN_ENTROPY = "train/entropy"
    TRAIN_APPROX_KL = "train/approx_kl"
    TRAIN_CLIP_FRACTION = "train/clip_fraction"
    TRAIN_TOTAL_OBJECTIVE = "train/total_objective"
    TRAIN_VALUE_FUNC_LOSS = "train/value_func_loss"
    TRAIN_ENTROPY_BONUS = "train/entropy_bonus"
    TRAIN_ADVANTAGE_MEAN = "train/advantage_mean"
    TRAIN_EXPLAINED_VARIANCE = "train/explained_variance"
    TRAIN_LEARNING_RATE = "train/learning_rate"
    TRAIN_CLIP_RANGE = "train/clip_range"

    RECONSTRUCTION_LOSS = "train/loss"
    RECONSTRUCTION_IOU_OCC = "train/iou_occ"
    RECONSTRUCTION_ACCURACY = "train/accuracy"
    RECONSTRUCTION_PRECISION = "train/precision"
    RECONSTRUCTION_RECALL = "train/recall"
    RECONSTRUCTION_F1 = "train/f1"
    RECONSTRUCTION_CHAMFER = "train/chamfer"

    VAL_IOU_MEAN = "val/iou_mean"
    VAL_FINAL_IOU_MEAN = "val/final_iou_mean"

    ENV_STEPS_PER_SECOND = "env_steps/s"

    # Register both log keys for each shared measurement point.
    _ignore_ = "count"
    for count in IOU_RAY_COUNTS:
        vars()[f"ROLLOUT_IOU_AFTER_{count}_RAYS"] = f"rollout/iou_after_{count}_rays"
        vars()[f"VAL_IOU_AFTER_{count}_RAYS"] = f"val/iou_after_{count}_rays"


ROLLOUT_IOU_BY_RAY_COUNT = {
    count: PPOMetric[f"ROLLOUT_IOU_AFTER_{count}_RAYS"] for count in IOU_RAY_COUNTS
}
VAL_IOU_BY_RAY_COUNT = {
    count: PPOMetric[f"VAL_IOU_AFTER_{count}_RAYS"] for count in IOU_RAY_COUNTS
}

RECONSTRUCTION_METRICS: dict[MetricName, PPOMetric] = {
    "loss": PPOMetric.RECONSTRUCTION_LOSS,
    "iou_occ": PPOMetric.RECONSTRUCTION_IOU_OCC,
    "accuracy": PPOMetric.RECONSTRUCTION_ACCURACY,
    "precision": PPOMetric.RECONSTRUCTION_PRECISION,
    "recall": PPOMetric.RECONSTRUCTION_RECALL,
    "f1": PPOMetric.RECONSTRUCTION_F1,
    "chamfer": PPOMetric.RECONSTRUCTION_CHAMFER,
}

EVAL_VIDEO_KEY = "eval/rollout"
EVAL_SAMPLED_VIDEO_KEY = "eval/rollout_sampled"
