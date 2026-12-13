import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch
import wandb
from torch import nn, optim


@dataclass
class TrainState:
    epoch: int
    model: nn.Module
    optimizer: optim.Optimizer
    lr_scheduler: optim.lr_scheduler.LRScheduler | None
    scaler: torch.amp.GradScaler
    callbacks: list["TrainingCallback"]

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch + 1,
            "model_state_dict": self.model.state_dict(),
            "model_config": getattr(self.model, "config", None),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict()
            if self.lr_scheduler
            else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "callbacks": [cb.state_dict() for cb in self.callbacks],
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }

    def load_state_dict(self, ckpt: dict) -> None:
        """Restore everything saved by state_dict(). Model must already be on its device."""
        self.epoch = ckpt["epoch"]
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if (
            self.lr_scheduler is not None
            and ckpt["lr_scheduler_state_dict"] is not None
        ):
            self.lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        for callback, cb_state in zip(self.callbacks, ckpt["callbacks"], strict=True):
            callback.load_state_dict(cb_state)
        rng = ckpt["rng"]
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])


class TrainingCallback(Protocol):
    """Base class — subclasses only override the hooks they need."""

    def on_epoch_end(
        self,
        state: TrainState,
        metrics: dict[str, float],
    ) -> None: ...

    def on_training_end(
        self,
        state: TrainState,
    ) -> None: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


class WandBLogger(TrainingCallback):
    """Logs the epoch metrics to the active wandb run."""

    def on_epoch_end(self, state: TrainState, metrics: dict[str, float]) -> None:
        if wandb.run is not None:
            wandb.run.log(metrics, step=state.epoch)

    def on_training_end(self, state: TrainState) -> None:
        pass

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


class WandBImageLogger(TrainingCallback):
    """Logs the model's probability maps on a fixed batch to wandb every n epochs.

    One row per sample: observation | probability map | target.
    Observation colours: unknown = gray, free = black, occupied (hit) = red.
    Probability map and target: 0 = black, 1 = white.
    """

    def __init__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        every_n_epochs: int = 1,
        num_samples: int = 4,
        scale: int = 4,
    ) -> None:
        self.x: torch.Tensor = x[:num_samples]  # (N, 3, H, W) [occupied, free, unknown]
        self.y: torch.Tensor = y[:num_samples]  # (N, 1, H, W)
        self.every_n_epochs: int = every_n_epochs
        self.scale: int = scale

    @staticmethod
    def _observation_rgb(x: np.ndarray) -> np.ndarray:
        """(3, H, W) bool [occupied, free, unknown] -> (H, W, 3) uint8."""
        occupied, free, _ = x
        rgb = np.full((*occupied.shape, 3), 128, dtype=np.uint8)
        rgb[free] = 0
        rgb[occupied] = (255, 0, 0)
        return rgb

    @staticmethod
    def _gray_rgb(p: np.ndarray) -> np.ndarray:
        """(H, W) in [0, 1] -> (H, W, 3) uint8."""
        return np.repeat((np.clip(p, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1)

    def _render(self, probs: np.ndarray) -> np.ndarray:
        x: np.ndarray = self.x.cpu().numpy().astype(bool)
        y: np.ndarray = self.y.cpu().numpy().astype(float)
        H, W = x.shape[-2:]
        sep_v = np.full((H, 2, 3), 255, dtype=np.uint8)
        rows: list[np.ndarray] = []
        for i in range(len(x)):
            row = np.concatenate(
                [
                    self._observation_rgb(x[i]),
                    sep_v,
                    self._gray_rgb(probs[i, 0]),
                    sep_v,
                    self._gray_rgb(y[i, 0]),
                ],
                axis=1,
            )
            rows.append(row)
            rows.append(np.full((2, row.shape[1], 3), 255, dtype=np.uint8))
        image = np.concatenate(rows[:-1], axis=0)
        return image.repeat(self.scale, axis=0).repeat(self.scale, axis=1)

    def on_epoch_end(self, state: TrainState, metrics: dict[str, float]) -> None:
        if wandb.run is None or state.epoch % self.every_n_epochs != 0:
            return
        model: nn.Module = state.model
        device: torch.device = next(model.parameters()).device
        was_training: bool = model.training
        model.eval()
        with torch.no_grad():
            probs = (
                torch.sigmoid(model(self.x.to(device).float())).float().cpu().numpy()
            )
        model.train(was_training)
        wandb.run.log(
            {
                "val/predictions": wandb.Image(
                    self._render(probs),
                    caption="observation | probability | target",
                )
            },
            step=state.epoch,
        )

    def on_training_end(self, state: TrainState) -> None:
        pass

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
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

    def _save(self, path: Path, state: TrainState) -> None:
        temporary = path.with_suffix(".tmp")
        torch.save(state.state_dict(), temporary)
        temporary.replace(path)

    def _is_better(self, new_metric: float, best_metric: float) -> bool:
        if self.mode == "min":
            return new_metric < best_metric
        elif self.mode == "max":
            return new_metric > best_metric

    def on_epoch_end(
        self,
        state: TrainState,
        metrics: dict[str, float],
    ) -> None:
        if (state.epoch + 1) % self.every_n_epochs == 0:
            self._save(self.save_dir / "latest.pt", state=state)
        if self.metric in metrics:
            new_metric: float = metrics[self.metric]
            if self.best_metric is None or self._is_better(
                new_metric, self.best_metric
            ):
                self.best_metric = new_metric
                self._save(self.save_dir / "best.pt", state=state)

    def on_training_end(
        self,
        state: TrainState,
    ) -> None:
        if self.save_to_wandb and wandb.run is not None:
            if (self.save_dir / "best.pt").exists():
                self._save_wandb_artifact(self.save_dir / "best.pt", alias="best")
            if (self.save_dir / "latest.pt").exists():
                self._save_wandb_artifact(self.save_dir / "latest.pt", alias="latest")

    def state_dict(self) -> dict:
        return {
            "best_metric": self.best_metric,
        }

    def load_state_dict(self, state: dict) -> None:
        self.best_metric = state.get("best_metric", None)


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
        state: TrainState,
        metrics: dict[str, float],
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
        state: TrainState,
    ) -> None:
        pass

    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience

    def state_dict(self) -> dict:
        return {
            "best_metric": self.best_metric,
            "epochs_without_improvement": self.epochs_without_improvement,
        }

    def load_state_dict(self, state: dict) -> None:
        self.best_metric = state.get("best_metric", None)
        self.epochs_without_improvement = state.get("epochs_without_improvement", 0)
