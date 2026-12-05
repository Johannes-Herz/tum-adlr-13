from collections.abc import Callable
from typing import Any

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchmetrics import MetricTracker
from tqdm.auto import tqdm

from tactex.reconstruction.callbacks import EarlyStopping, TrainingCallback
from tactex.reconstruction.evaluation import evaluate
from tactex.timings import timed


@timed()
def train(
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: optim.Optimizer,
    train_tracker: MetricTracker,
    val_tracker: MetricTracker,
    epochs: int,
    device: torch.device,
    lr_scheduler: optim.lr_scheduler.LRScheduler | None = None,
    start_epoch: int | None = None,
    callbacks: list[TrainingCallback] | None = None,
    use_amp: bool = False,
) -> None:
    """Train a model and track training and validation metrics per epoch.

    Each epoch runs one pass over ``train_dataloader`` (forward, loss, backward,
    optimizer step), then evaluates on ``val_dataloader``. Metrics are recorded
    in the given trackers, which are modified in place. Calling ``train`` again
    with the same trackers continues the history: epoch numbering starts at the
    trackers' current step count.

    Args:
        model: Model to train. Moved to ``device``; its parameters must be the
            ones registered in ``optimizer``.
        train_dataloader: Yields ``(x, y)`` batches for training.
        val_dataloader: Yields ``(x, y)`` batches for validation.
        loss_fn: Loss on ``(logits, targets)``, used for backpropagation.
            Targets are passed as float tensors.
        optimizer: Optimizer over ``model.parameters()``.
        train_tracker: Tracks metrics on the training batches. Receives detached
            logits and integer targets; one step per epoch.
        val_tracker: Tracks metrics on the validation set; one step per epoch.
        epochs: Number of epochs to train in this call.
        device: Device for the model, the trackers, and all batches.
        lr_scheduler: Optional scheduler, stepped once per epoch after
            evaluation (``ReduceLROnPlateau`` receives ``val/loss``).
        callbacks: Optional list of :class:`TrainingCallback` instances whose
            ``on_epoch_end`` hook is invoked once per epoch with the epoch
            index, computed metric dictionary, model, optimizer, and
            lr_scheduler.

    Returns:
        None. Results are available through ``train_tracker`` and ``val_tracker``
        (e.g. ``compute_all()``, ``best_metric()``).
    """
    model.to(device)
    train_tracker.to(device)
    val_tracker.to(device)

    amp_enabled: bool = use_amp and device.type == "cuda"
    scaler: torch.amp.GradScaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start: int = train_tracker.n_steps if start_epoch is None else start_epoch

    with tqdm(
        range(start, start + epochs), desc="Training...", unit="epoch", leave=True
    ) as epoch_tqdm:
        for epoch in epoch_tqdm:
            # --- Training ---
            model.train()
            train_tracker.increment()

            with tqdm(
                train_dataloader, desc=f"Epoch {epoch}...", unit="batch", leave=False
            ) as batch_tqdm:
                for x_batch, y_batch in batch_tqdm:
                    with timed("train.batch"):
                        x_batch, y_batch = (
                            x_batch.to(device, torch.float32),
                            y_batch.to(device, torch.float32),
                        )
                        with (
                            timed("train.forward"),
                            torch.amp.autocast(
                                "cuda", dtype=torch.float16, enabled=amp_enabled
                            ),
                        ):
                            logit_batch: torch.Tensor = model(x_batch)
                        with timed("train.loss"):
                            loss = loss_fn(logit_batch.float(), y_batch)
                        with timed("train.zero_grad"):
                            optimizer.zero_grad()
                        with timed("train.backward"):
                            scaler.scale(loss).backward()
                        with timed("train.step"):
                            scaler.step(optimizer)
                            scaler.update()
                        with timed("train.metrics"):
                            train_tracker.update(
                                logit_batch.detach().float(), y_batch.long()
                            )

                        batch_tqdm.set_postfix(loss=f"{loss.item():.4f}")

            # --- Evaluation ---
            val_tracker.increment()
            evaluate(model, val_dataloader, val_tracker, device, use_amp=use_amp)

            # ---- Report ----
            results: dict[str, Any] = {
                k: v.item() for k, v in train_tracker.compute().items()
            } | {k: v.item() for k, v in val_tracker.compute().items()}
            epoch_tqdm.set_postfix(
                {
                    k: f"{v:.4f}"
                    for k, v in results.items()
                    if k in ("train/loss", "val/loss", "val/iou_occ")
                }
            )

            if lr_scheduler is not None:
                if isinstance(lr_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    lr_scheduler.step(results["val/loss"])
                else:
                    lr_scheduler.step()

            if callbacks is not None:
                with timed("train.callbacks"):
                    for callback in callbacks:
                        callback.on_epoch_end(
                            epoch=epoch,
                            metrics=results,
                            model=model,
                            optimizer=optimizer,
                            lr_scheduler=lr_scheduler,
                        )
                if any(
                    isinstance(cb, EarlyStopping) and cb.should_stop()
                    for cb in callbacks
                ):
                    break

        if callbacks is not None:
            with timed("train.callbacks"):
                for callback in callbacks:
                    callback.on_training_end(
                        model,
                        optimizer,
                        lr_scheduler,
                    )
