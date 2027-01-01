from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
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
    "boundary_f1",
    "boundary_f1_best",
    "best_threshold",
]

# Only computed on the validation set, to keep training fast.
VAL_ONLY_METRICS: set[MetricName] = {"boundary_f1_best", "best_threshold"}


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
    """Symmetric Chamfer distance between occupancy grids, in cells.

    Per shape, the mean Euclidean distance from each target point to the nearest
    predicted point plus the reverse, averaged over all shapes. Points are the
    boundary cells (``mode="contour"``) or all occupied cells (``mode="full"``).

    Shapes whose prediction or target has no points are skipped.
    """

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

    @staticmethod
    def _boundary(grid: torch.Tensor) -> torch.Tensor:
        """Occupied cells of ``(B, H, W)`` with a free 8-neighbour inside the grid."""
        free: torch.Tensor = (~grid).float()
        return grid & (F.max_pool2d(free, kernel_size=3, stride=1, padding=1) > 0.5)

    @staticmethod
    def _min_plus_last_dim(cost: torch.Tensor) -> torch.Tensor:
        """Return ``min_k cost[..., k] + (i - k)**2`` for every index ``i``."""
        index: torch.Tensor = torch.arange(
            cost.shape[-1], device=cost.device, dtype=cost.dtype
        )
        result: torch.Tensor = torch.full_like(cost, float("inf"))
        # Looping over k keeps memory at the size of the grid.
        for k in range(cost.shape[-1]):
            result = torch.minimum(result, cost[..., k : k + 1] + (index - k) ** 2)
        return result

    @classmethod
    def _distance_to(cls, mask: torch.Tensor) -> torch.Tensor:
        """Exact Euclidean distance from every cell to the nearest cell in ``mask``.

        The squared distance separates into a pass along each axis.

        Args:
            mask: Boolean grid of shape ``(B, H, W)``.
        Returns:
            Distances of shape ``(B, H, W)``; ``inf`` where the mask is empty.
        """
        cost: torch.Tensor = torch.zeros(mask.shape, device=mask.device).masked_fill(
            ~mask, float("inf")
        )
        cost = cls._min_plus_last_dim(cost)
        cost = cls._min_plus_last_dim(cost.transpose(1, 2)).transpose(1, 2)
        return cost.sqrt()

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
            pred_points: torch.Tensor = self._boundary(preds_binary)
            target_points: torch.Tensor = self._boundary(target_binary)
        elif self.mode == "full":
            pred_points = preds_binary
            target_points = target_binary
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        dims: tuple[int, int] = (1, 2)
        n_pred: torch.Tensor = pred_points.sum(dims)
        n_target: torch.Tensor = target_points.sum(dims)
        valid: torch.Tensor = (n_pred > 0) & (n_target > 0)

        target_to_pred: torch.Tensor = self._distance_to(pred_points).masked_fill(
            ~target_points, 0.0
        ).sum(dims) / n_target.clamp(min=1)
        pred_to_target: torch.Tensor = self._distance_to(target_points).masked_fill(
            ~pred_points, 0.0
        ).sum(dims) / n_pred.clamp(min=1)

        distance: torch.Tensor = target_to_pred + pred_to_target
        self.chamfer_distance += distance.masked_fill(~valid, 0.0).sum()
        self.n_samples += valid.sum()

    def compute(self) -> torch.Tensor:
        """Return the mean Chamfer distance over all samples seen since the last reset."""
        if self.n_samples == 0:
            return torch.tensor(float("nan"), device=self.chamfer_distance.device)
        return self.chamfer_distance / self.n_samples


class BoundaryF1Metric(Metric):
    """Boundary F1 score with a pixel tolerance, averaged over shapes.

    Precision is the fraction of predicted boundary cells within ``tolerance``
    cells of the target boundary; recall is the reverse. The score is their
    harmonic mean per shape, so every shape counts equally regardless of its area.

    Compared to IoU, a small boundary offset on a thin shape is not punished as
    if the shape were missing. Compared to the Chamfer distance, it is bounded in
    ``[0, 1]``, runs batched on the GPU, and counts empty predictions as 0
    instead of skipping them.

    Errors up to ``tolerance`` cells are invisible to this metric, so keep the
    tolerance small relative to the resolution (1 is meant for 64x64 grids).
    """

    is_differentiable: bool = False
    higher_is_better: bool = True
    full_state_update: bool = False

    def __init__(self, threshold: float = 0.5, tolerance: int = 1):
        """
        Args:
            threshold: Probability above which a cell counts as occupied.
            tolerance: Maximum distance in cells (Chebyshev, i.e. diagonal
                neighbours have distance 1) at which boundary cells match.
        """
        super().__init__()
        if tolerance < 0:
            raise ValueError(f"tolerance must be >= 0, got {tolerance}")
        self.threshold: float = threshold
        self.tolerance: int = tolerance
        self.add_state("score_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("n_samples", default=torch.tensor(0), dist_reduce_fx="sum")

    @staticmethod
    def _boundary(grid: torch.Tensor) -> torch.Tensor:
        """Occupied cells with a free 8-neighbour; outside the grid counts as free."""
        free: torch.Tensor = F.pad(1.0 - grid, (1, 1, 1, 1), value=1.0)
        return grid * F.max_pool2d(free, kernel_size=3, stride=1)

    def _dilate(self, boundary: torch.Tensor) -> torch.Tensor:
        """Mark all cells within ``tolerance`` of a boundary cell."""
        return F.max_pool2d(
            boundary,
            kernel_size=2 * self.tolerance + 1,
            stride=1,
            padding=self.tolerance,
        )

    def _f1_per_shape(
        self, preds: torch.Tensor, target: torch.Tensor, thresholds: tuple[float, ...]
    ) -> torch.Tensor:
        """Boundary F1 of every shape at every threshold, shape ``(B, T)``."""
        if preds.ndim == 3:
            preds = preds.unsqueeze(1)
        if target.ndim == 3:
            target = target.unsqueeze(1)

        is_probability: torch.Tensor = ((preds >= 0) & (preds <= 1)).all()
        probs: torch.Tensor = torch.where(is_probability, preds, preds.sigmoid())
        # One channel per threshold: (B, T, H, W).
        cutoffs: torch.Tensor = probs.new_tensor(thresholds).view(1, -1, 1, 1)
        pred_boundary: torch.Tensor = self._boundary((probs > cutoffs).float())
        target_boundary: torch.Tensor = self._boundary((target > 0.5).float())

        dims: tuple[int, ...] = (2, 3)
        n_pred: torch.Tensor = pred_boundary.sum(dims)
        n_target: torch.Tensor = target_boundary.sum(dims)
        precision: torch.Tensor = (pred_boundary * self._dilate(target_boundary)).sum(
            dims
        ) / n_pred.clamp(min=1)
        recall: torch.Tensor = (target_boundary * self._dilate(pred_boundary)).sum(
            dims
        ) / n_target.clamp(min=1)

        # One side empty: both terms are 0, so F1 is 0. Both empty: perfect match.
        f1: torch.Tensor = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
        return torch.where((n_pred == 0) & (n_target == 0), torch.ones_like(f1), f1)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Add the scores of one batch.

        Args:
            preds: Logits or probabilities of shape ``(B, H, W)`` or
                ``(B, 1, H, W)``. As in torchmetrics, the sigmoid is only applied
                if any value lies outside ``[0, 1]``.
            target: Occupancy grids of the same shape.
        """
        f1: torch.Tensor = self._f1_per_shape(preds, target, (self.threshold,))
        self.score_sum += f1.sum()
        self.n_samples += f1.numel()

    def compute(self) -> torch.Tensor:
        """Return the mean score over all shapes seen since the last reset."""
        return self.score_sum / self.n_samples


class BestBoundaryF1Metric(BoundaryF1Metric):
    """Boundary F1 at the threshold that scores best over all shapes.

    Scores every threshold in ``thresholds`` and returns the highest mean score.
    ``BestThresholdMetric`` returns the threshold that reached it. The threshold is
    chosen anew after every reset, so it can differ between epochs.
    """

    def __init__(
        self,
        thresholds: tuple[float, ...] = (
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
        ),
        tolerance: int = 1,
    ):
        """
        Args:
            thresholds: Probabilities to try as the limit for occupied cells.
            tolerance: See ``BoundaryF1Metric``.
        """
        super().__init__(tolerance=tolerance)
        self.thresholds: tuple[float, ...] = thresholds
        self.add_state(
            "score_sum", default=torch.zeros(len(thresholds)), dist_reduce_fx="sum"
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Add the scores of one batch, see ``BoundaryF1Metric.update``."""
        f1: torch.Tensor = self._f1_per_shape(preds, target, self.thresholds)
        self.score_sum += f1.sum(dim=0)
        self.n_samples += f1.shape[0]

    def compute(self) -> torch.Tensor:
        """Return the mean score since the last reset at the best threshold."""
        return (self.score_sum / self.n_samples).max()


class BestThresholdMetric(BestBoundaryF1Metric):
    """The threshold that ``BestBoundaryF1Metric`` picks.

    In a ``MetricCollection``, both share their scores, so this costs nothing extra.
    """

    def compute(self) -> torch.Tensor:
        """Return the threshold with the best mean score since the last reset."""
        return self.score_sum.new_tensor(self.thresholds)[self.score_sum.argmax()]


REGISTRY: dict[MetricName, type[Metric]] = {
    "loss": LossMetric,
    "iou_occ": BinaryJaccardIndex,
    "accuracy": BinaryAccuracy,
    "precision": BinaryPrecision,
    "recall": BinaryRecall,
    "f1": BinaryF1Score,
    "chamfer": ChamferDistanceMetric,
    "boundary_f1": BoundaryF1Metric,
    "boundary_f1_best": BestBoundaryF1Metric,
    "best_threshold": BestThresholdMetric,
}


def _build_metric(
    name: MetricName,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    threshold: float,
) -> Metric:
    if name == "loss":
        return LossMetric(loss_fn=loss_fn)
    if name in ("boundary_f1_best", "best_threshold"):  # try their own thresholds
        return REGISTRY[name]()
    return REGISTRY[name](threshold=threshold)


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
            ``"accuracy"``, ``"precision"``, ``"recall"``, ``"f1"``, ``"chamfer"``,
            ``"boundary_f1"``, ``"boundary_f1_best"``, and ``"best_threshold"``.
    Returns:
        MetricCollection with one entry per requested name. Every metric defines ``higher_is_better``.
    """
    return MetricCollection(
        metrics={
            name: _build_metric(name, loss_fn=loss_fn, threshold=threshold)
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
    ``best_metric()`` relies on. Metrics in ``VAL_ONLY_METRICS`` are left out of
    the training tracker.

    Create new trackers for every new model or run; reusing them continues the
    previous history.

    Args:
        metrics: Template collection, e.g. from ``build_metrics``. Not modified.
        device: Device the trackers are moved to.

    Returns:
        ``(train_tracker, val_tracker)``.
    """

    def build(names: list[str], prefix: str) -> MetricTracker:
        collection = MetricCollection(
            {n: metrics[n].clone() for n in names}, prefix=prefix
        )
        maximize: list[bool] = [bool(m.higher_is_better) for m in collection.values()]
        return MetricTracker(collection, maximize=maximize).to(device)

    names: list[str] = list(metrics.keys(keep_base=True))
    train_names: list[str] = [n for n in names if n not in VAL_ONLY_METRICS]
    return build(train_names, "train/"), build(names, "val/")
