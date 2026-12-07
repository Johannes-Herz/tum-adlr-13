import os
from pathlib import Path
from typing import Literal, Protocol, Self

import torch
import wandb
from torch import nn, optim

from tactex.configs import FileConfig
from tactex.settings import get_settings


class TrainingConfig(FileConfig):
    pass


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


class WandBRun(TrainingCallback):
    """Callback for logging metrics to Weights & Biases."""

    def __init__(
        self,
        entity: str | None = None,
        project: str | None = None,
        id: str | None = None,
        name: str | None = None,
        config: dict | None = None,
        resume: Literal["allow", "must", "never"] | None = "allow",
        sync_tensorboard: bool = False,
    ) -> None:
        if os.environ.get("WANDB_API_KEY") is None:
            raise ValueError(
                "WANDB_API_KEY is not set. Please set it to your Weights & Bias account API key to use WandBRun."
            )
        if os.environ.get("WANDB_MODE", "online") == "offline":
            print("Warning: WANDB_MODE=offline, so WandBRun will not log metrics.")
        self.run: wandb.Run = wandb.run or wandb.init(
            entity=entity,
            project=project,
            id=id,
            name=name,
            dir=str(get_settings().data_root / "wandb"),
            resume=resume,
            config=config,
            sync_tensorboard=sync_tensorboard,
        )
        self.sync_tensorboard: bool = sync_tensorboard

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.run.finish()

    def on_epoch_end(
        self,
        epoch: int,
        metrics: dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
        if wandb.run is None or self.sync_tensorboard:
            return
        self.run.log(metrics, step=epoch)

    def on_training_end(
        self,
        model: nn.Module,
        optimizer: optim.Optimizer,
        lr_scheduler: optim.lr_scheduler.LRScheduler | None,
    ) -> None:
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

    def _save_wandb_artifact(self, path: Path, alias: str) -> None:
        artifact = wandb.Artifact(name=f"checkpoint-{wandb.run.id}", type="model")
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
