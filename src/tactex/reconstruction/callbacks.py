from pathlib import Path
from typing import Literal, Protocol

import torch
import wandb
from torch import nn, optim


class TrainingCallback(Protocol):
    """Base class — subclasses only override the hooks they need."""

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None: ...

    def on_training_end(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None: ...


class WandBLogger(TrainingCallback):
    """Logs the epoch metrics to the active wandb run."""

    def on_epoch_end(self, epoch, metrics, model, optimizer, lr_scheduler) -> None:
        if wandb.run is not None:
            wandb.run.log(metrics, step=epoch)

    def on_training_end(self, model, optimizer, lr_scheduler) -> None:
        pass


class Checkpointer(TrainingCallback):
    """Callback for saving model checkpoints."""

    def __init__(
        self,
        save_dir: Path,
        every_n_epochs: int,
        metric: str,
        mode: str,
        save_to_wandb: bool,
        run_metadata: dict | None = None,
    ) -> None:
        self.save_dir: Path = save_dir
        self.every_n_epochs: int = every_n_epochs
        self.metric: str = metric
        self.mode: Literal["min", "max"] = mode
        self.save_to_wandb: bool = save_to_wandb
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_metric: float | None = None
        self.run_metadata = dict(run_metadata or {})

    @classmethod
    def checkpoint_name(cls, run_id: str, epoch: int | None) -> str:
        if epoch is None:
            return f"checkpoint-{run_id}.pt"
        else:
            return f"checkpoint-{run_id}_{epoch}.pt"

    def _save_wandb_artifact(self, path: Path, alias: str) -> None:
        artifact = wandb.Artifact(
            name=f"{self.checkpoint_name(wandb.run.id, None)}", type="model"
        )
        artifact.add_file(str(path), name=path.name)
        wandb.run.log_artifact(artifact, aliases=[alias])

    def _save(
        self,
        path: Path,
        epoch: int,
        metrics: dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        state = {
            **self.run_metadata,
            "epoch": epoch + 1,
            "model_config": getattr(model, "config", None),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr_scheduler_state_dict": (
                lr_scheduler.state_dict() if lr_scheduler is not None else None
            ),
            "metrics": metrics,
            "best_metric": self.best_metric,
        }

        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    def _is_better(self, new_metric: float, best_metric: float) -> bool:
        if self.mode == "min":
            return new_metric < best_metric
        elif self.mode == "max":
            return new_metric > best_metric

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        if (epoch + 1) % self.every_n_epochs == 0:
            self._save(
                self.save_dir / "latest.pt",
                epoch,
                metrics,
                model,
                optimizer,
                lr_scheduler,
            )
        if self.metric in metrics:
            new_metric: float = metrics[self.metric]
            if self.best_metric is None or self._is_better(
                new_metric, self.best_metric
            ):
                self.best_metric = new_metric
                self._save(
                    self.save_dir / "best.pt",
                    epoch,
                    metrics,
                    model,
                    optimizer,
                    lr_scheduler,
                )

    def on_training_end(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        if self.save_to_wandb and wandb.run is not None:
            if (self.save_dir / "best.pt").exists():
                self._save_wandb_artifact(self.save_dir / "best.pt", alias="best")
            if (self.save_dir / "latest.pt").exists():
                self._save_wandb_artifact(self.save_dir / "latest.pt", alias="latest")


class EarlyStopping(TrainingCallback):
    """Callback for early stopping based on a monitored metric."""

    def __init__(
        self,
        patience: int,
        metric: str,
        mode: Literal["min", "max"],
    ) -> None:
        self.patience: int = patience
        self.metric: str = metric
        self.mode: Literal["min", "max"] = mode
        self.best_metric: float | None = None
        self.epochs_without_improvement: int = 0

    def _is_better(self, new_metric: float, best_metric: float) -> bool:
        if self.mode == "min":
            return new_metric < best_metric
        elif self.mode == "max":
            return new_metric > best_metric

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        if self.metric in metrics:
            new_metric: float = metrics[self.metric]
            if self.best_metric is None or self._is_better(
                new_metric, self.best_metric
            ):
                self.best_metric = new_metric
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

    def on_training_end(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        pass

    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience
