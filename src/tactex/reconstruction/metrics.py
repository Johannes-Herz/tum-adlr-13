from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torchmetrics import Metric, MetricCollection, MetricTracker
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryJaccardIndex,
    BinaryPrecision,
    BinaryRecall,
)

MetricName = Literal[
    "loss",
    "iou_occ",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "chamfer",
]


class LossMetric(Metric):
    """Sample-weighted mean of a loss over all batches since the last reset.

    Lets the training loss live in a ``MetricCollection`` next to the other
    metrics, with the same ``update(preds, target)`` signature.

    Assumes ``loss_fn`` uses mean reduction and that all samples have the same
    number of elements (e.g. fixed-size grids), so that batch mean times batch
    size equals the batch sum.
    """

    is_differentiable: bool = False
    higher_is_better: bool = False
    full_state_update: bool = False

    def __init__(self, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
        """
        Args:
            loss_fn: Loss on ``(logits, targets)`` with mean reduction, e.g.
                ``nn.BCEWithLogitsLoss()``.
        """
        super().__init__()
        self.loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = loss_fn
        self.add_state("loss_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predictions: torch.Tensor, target: torch.Tensor):
        """Add the loss of one batch.

        Args:
            predictions: Logits of shape ``(B, ...)``.
            target: Targets of the same shape; converted to float for the loss.
        """
        batch_size: int = predictions.shape[0]
        loss: torch.Tensor = self.loss_fn(predictions, target.float()).detach()
        self.loss_sum += loss * batch_size
        self.n_samples += batch_size

    def compute(self) -> torch.Tensor:
        """Return the mean loss over all samples seen since the last reset."""
        return self.loss_sum / self.n_samples


class ChamferDistanceMetric(Metric):
    """Computes the Chamfer distance between two point clouds."""

    is_differentiable: bool = False
    higher_is_better: bool = False
    full_state_update: bool = False

    def __init__(
        self,
        threshold: float = 0.5,
        mode: Literal["contour", "full"] = "contour",
    ):
        super().__init__()
        self.add_state(
            "chamfer_distance", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("n_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.threshold: float = threshold
        self.mode: Literal["contour", "full"] = mode

    def _extract_boundary_points(self, grid: torch.Tensor) -> list[np.ndarray]:
        """Extract boundary points from a binary occupancy grid.

        Args:
            grid: Binary occupancy grid of shape ``(B, H, W)``.
        Returns:
            Boundary points of shape ``(B, N, 2)``, where ``N`` is the number of
            boundary points in each batch.
        """
        grid_f: torch.Tensor = grid.to(torch.float32)
        eroded: torch.Tensor = -F.max_pool2d(
            -grid_f, kernel_size=3, stride=1, padding=1
        )
        boundary_masks: np.ndarray = ((grid_f > 0.5) & (eroded < 0.5)).cpu().numpy()
        return [
            np.argwhere(boundary_mask).astype(np.float32)
            for boundary_mask in boundary_masks
        ]

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Add the Chamfer distance of one batch.

        Args:
            preds: Predicted occupancy grid of shape ``(B, H, W)``.
            target: Target occupancy grid of shape ``(B, H, W)``.
        """
        if preds.ndim == 4:
            preds = preds.squeeze(1)
        if target.ndim == 4:
            target = target.squeeze(1)

        preds_binary: torch.Tensor = (torch.sigmoid(preds) > self.threshold).to(
            torch.bool
        )
        target_binary: torch.Tensor = (target > 0.5).to(torch.bool)

        if self.mode == "contour":
            pred_points: list[np.ndarray] = self._extract_boundary_points(preds_binary)
            target_points: list[np.ndarray] = self._extract_boundary_points(
                target_binary
            )
        elif self.mode == "full":
            pred_points: list[np.ndarray] = [
                np.argwhere(pred.detach().cpu().numpy()).astype(np.float32)
                for pred in preds_binary
            ]
            target_points: list[np.ndarray] = [
                np.argwhere(target.detach().cpu().numpy()).astype(np.float32)
                for target in target_binary
            ]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        chamfer_distance: float = 0.0
        num_samples: int = 0
        for pred_batch, target_batch in zip(pred_points, target_points):
            if len(pred_batch) == 0 or len(target_batch) == 0:
                continue

            pred_tree: cKDTree = cKDTree(pred_batch)
            target_tree: cKDTree = cKDTree(target_batch)
            dist_target_to_pred, _ = pred_tree.query(target_batch, k=1)
            dist_pred_to_target, _ = target_tree.query(pred_batch, k=1)

            chamfer_distance += float(
                np.mean(dist_target_to_pred) + np.mean(dist_pred_to_target)
            )
            num_samples += 1

        self.chamfer_distance += chamfer_distance
        self.n_samples += num_samples

    def compute(self) -> torch.Tensor:
        """Return the mean Chamfer distance over all samples seen since the last reset."""
        if self.n_samples == 0:
            return torch.tensor(float("nan"), device=self.chamfer_distance.device)
        return self.chamfer_distance / self.n_samples


REGISTRY: dict[MetricName, type[Metric]] = {
    "loss": LossMetric,
    "iou_occ": BinaryJaccardIndex,
    "accuracy": BinaryAccuracy,
    "precision": BinaryPrecision,
    "recall": BinaryRecall,
    "f1": BinaryF1Score,
    "chamfer": ChamferDistanceMetric,
}


def build_metrics(
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    threshold: float,
    metrics: list[MetricName] | None = None,
) -> MetricCollection:
    """Build the metric collection for binary occupancy reconstruction.

    All metrics take ``(logits, long_targets)``. The classification metrics
    refer to the occupied class, with logits turned into occupied/free by
    ``threshold`` on the sigmoid probability.

    Args:
        loss_fn: Loss tracked as ``"loss"``; should be the training loss.
        threshold: Probability above which a cell counts as occupied.
        metrics: Optional list of metric names to include. If ``None``, all metrics are included. Valid names are ``"loss"``, ``"iou_occ"``,
            ``"accuracy"``, ``"precision"``, ``"recall"``, ``"f1"``, and ``"chamfer"``.
    Returns:
        MetricCollection with keys ``loss``, ``iou_occ``, ``accuracy``, ``precision``,
        ``recall`` and ``f1``. Every metric defines ``higher_is_better``.
    """
    return MetricCollection(
        metrics={
            name: REGISTRY[name](loss_fn=loss_fn)
            if name == "loss"
            else REGISTRY[name](threshold=threshold)
            for name in (metrics or REGISTRY.keys())
        }
    )


def build_trackers(
    metrics: MetricCollection, device: torch.device
) -> tuple[MetricTracker, MetricTracker]:
    """Build one tracker for training and one for validation.

    Each tracker wraps a copy of ``metrics`` with the prefix ``"train/"`` or
    ``"val/"`` and records one result per epoch. Whether higher or lower is
    better is taken from each metric's ``higher_is_better``, which
    ``best_metric()`` relies on.

    Create new trackers for every new model or run; reusing them continues the
    previous history.

    Args:
        metrics: Template collection, e.g. from ``build_metrics``. Not modified.
        device: Device the trackers are moved to.

    Returns:
        ``(train_tracker, val_tracker)``.
    """
    maximize: list[bool] = [bool(m.higher_is_better) for m in metrics.values()]
    train_tracker: MetricTracker = MetricTracker(
        metrics.clone(prefix="train/"), maximize=maximize
    )
    train_tracker.to(device)
    val_tracker: MetricTracker = MetricTracker(
        metrics.clone(prefix="val/"), maximize=maximize
    )
    val_tracker.to(device)
    return train_tracker, val_tracker
