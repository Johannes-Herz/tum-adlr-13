from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from torchmetrics import MetricCollection

from tactex.data.datasets import build_dataset
from tactex.manager import ModuleManager
from tactex.reconstruction.callbacks import (
    Checkpointer,
    EarlyStopping,
    TrainState,
    WandBImageLogger,
    WandBLogger,
)
from tactex.reconstruction.config import (
    DataConfig,
    LossConfig,
    LRSchedulerConfig,
    MetricConfig,
    ModelConfig,
    OptimizerConfig,
    TrainConfig,
)
from tactex.reconstruction.data import (
    OptimizedTactileCollate,
    build_dataloader,
)
from tactex.reconstruction.metrics import build_metrics, build_trackers
from tactex.reconstruction.registry import LOSSES, LR_SCHEDULERS, MODELS, OPTIMIZERS
from tactex.reconstruction.training import train
from tactex.settings import TEST_SEED, VAL_SEED, get_settings
from tactex.training.manager import TrainManager as BaseTrainManager
from tactex.training.wandb import WandBRun


class ModelManager(ModuleManager[ModelConfig]):
    def build(self) -> torch.nn.Module:
        model_config: ModelConfig = self.config
        checkpoint: dict | None = None
        if model_config.ckpt_path is not None:
            ckpt_path: Path = self._resolve_checkpoint(model_config.ckpt_path)
            checkpoint: dict = torch.load(
                f=ckpt_path, map_location="cpu", weights_only=False
            )
            model_config = ModelConfig.model_validate(checkpoint["model_config"])

        model_cls: type[torch.nn.Module] = MODELS.get(model_config.type)
        if model_cls is None:
            raise ValueError(f"Unsupported model type: {model_config.type}")

        factory: Callable[..., torch.nn.Module] = (
            model_cls if model_config.widths is not None else model_cls.from_depth
        )
        model: torch.nn.Module = factory(**self.extract_kwargs(factory, model_config))

        if checkpoint is not None:
            model.load_state_dict(checkpoint["model_state_dict"])
        return model

    @staticmethod
    def _resolve_checkpoint(path: str | Path) -> Path:
        WANDB_PREFIX: str = "wandb://"
        if isinstance(path, str) and path.startswith(WANDB_PREFIX):
            import wandb

            path, alias = path.removeprefix(WANDB_PREFIX).rsplit(":", maxsplit=1)
            entity, project, run_id = path.split("/")
            target: Path = (
                get_settings().models_root / "wandb" / entity / project / run_id
            )
            wandb.Api().artifact(
                f"{entity}/{project}/{Checkpointer.checkpoint_name(run_id, None)}:{alias}"
            ).download(root=str(target))
            return target / f"{alias}.pt"
        path = Path(path)
        if not path.is_absolute():
            path = get_settings().models_root / path

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

        return path


class OptimizerManager(ModuleManager[OptimizerConfig]):
    def build(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        cls = OPTIMIZERS.get(self.config.type)
        if cls is None:
            raise ValueError(f"Unsupported optimizer type: {self.config.type}")
        return cls(model.parameters(), **self.extract_kwargs(cls, self.config))


class LRSchedulerManager(ModuleManager[LRSchedulerConfig]):
    def build(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler._LRScheduler | None:
        cls = LR_SCHEDULERS.get(self.config.type)
        return (
            cls(optimizer, **self.extract_kwargs(cls, self.config))
            if cls is not None
            else None
        )


class DataManager(ModuleManager[DataConfig]):
    def _build_dataloader(
        self,
        dataset: ConcatDataset | Dataset,
        seed: int,
        split: Literal["train", "val", "test"] = "train",
    ) -> torch.utils.data.DataLoader:
        return build_dataloader(
            dataset=dataset,
            batch_size=self.config.batch_size,
            shuffle=(split == "train"),
            resolution=self.config.resolution,
            max_rays=self.config.max_rays,
            name=f"{split}.dataloader",
            seed=seed,
            num_workers=self.config.num_workers if split == "train" else 0,
            optimized=True,
            per_process=(split == "train"),
            augment=self.config.augment and split == "train",
        )

    def build(
        self,
        seed: int,
        splits: tuple[Literal["train", "val", "test"], ...] = ("train", "val", "test"),
    ) -> tuple:
        seeds: dict[Literal["train", "val", "test"], int] = {
            "train": seed,
            "val": VAL_SEED,
            "test": TEST_SEED,
        }
        return tuple(
            self._build_dataloader(
                build_dataset(config=self.config, split=split),
                seed=seeds[split],
                split=split,
            )
            for split in splits
        )


class LossManager(ModuleManager[LossConfig]):
    def build(self) -> torch.nn.Module:
        cls = LOSSES.get(self.config.type)
        if cls is None:
            raise ValueError(f"Unsupported loss type: {self.config.type}")
        return cls(**self.extract_kwargs(cls, self.config))


class MetricManager(ModuleManager[MetricConfig]):
    def build(self, loss_fn: torch.nn.Module | None = None) -> MetricCollection:
        return build_metrics(
            loss_fn=loss_fn,
            threshold=self.config.threshold,
            metrics=self.config.names,
        )


class TrainManager(BaseTrainManager[TrainConfig]):
    def _get_callbacks(
        self, cfg: TrainConfig, run_dir: Path, run: WandBRun | None
    ) -> list:
        callbacks: list = []
        if run is not None:
            callbacks.append(WandBLogger())
        if cfg.early_stopping_patience is not None:
            callbacks.append(
                EarlyStopping(
                    patience=cfg.early_stopping_patience,
                    metric=cfg.early_stopping_metric,
                    mode=cfg.early_stopping_mode,
                )
            )
        if cfg.ckpt_every > 0:
            callbacks.append(
                Checkpointer(
                    save_dir=run_dir,
                    every_n_epochs=cfg.ckpt_every,
                    metric="val/iou_occ",
                    mode="max",
                    save_to_wandb=run is not None,
                )
            )
        if run is not None and cfg.image_every > 0:
            dataset: ConcatDataset = build_dataset(config=cfg.data, split="val")
            indices: np.ndarray = np.linspace(
                0, len(dataset) - 1, num=cfg.num_images, dtype=int
            )
            x, y = OptimizedTactileCollate(
                cfg.data.resolution, cfg.data.max_rays, seed=VAL_SEED, per_process=False
            )([dataset[i] for i in indices])
            callbacks.append(
                WandBImageLogger(
                    x=x,
                    y=y,
                    every_n_epochs=cfg.image_every,
                    num_samples=cfg.num_images,
                )
            )
        return callbacks

    def _build_modules(self, cfg: TrainConfig) -> tuple:
        model: torch.nn.Module = ModelManager(cfg.model).build()
        train_dataloader, val_dataloader = DataManager(cfg.data).build(
            splits=("train", "val"), seed=cfg.seed
        )
        # val_dataloader = list(val_dataloader) # Note: Activate this to fix casted rays -> how can we make this better?
        loss_fn: torch.nn.Module = LossManager(cfg.loss).build()
        optimizer: torch.optim.Optimizer = OptimizerManager(cfg.optimizer).build(
            model=model
        )
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = LRSchedulerManager(
            cfg.lr_scheduler
        ).build(optimizer=optimizer)
        scaler: torch.amp.GradScaler = torch.amp.GradScaler(
            "cuda", enabled=cfg.use_amp and cfg.device.type == "cuda"
        )
        metrics = MetricManager(cfg.metrics).build(loss_fn=loss_fn)
        train_tracker, val_tracker = build_trackers(metrics=metrics, device=cfg.device)
        val_dataloader = list(val_dataloader)

        return (
            model,
            train_dataloader,
            val_dataloader,
            loss_fn,
            optimizer,
            lr_scheduler,
            scaler,
            train_tracker,
            val_tracker,
        )

    def _train(self, cfg: TrainConfig, run_dir: Path, run: WandBRun | None) -> None:
        (
            model,
            train_loader,
            val_loader,
            loss_fn,
            optimizer,
            lr_scheduler,
            scaler,
            train_tracker,
            val_tracker,
        ) = self._build_modules(cfg)

        state: TrainState = TrainState(
            epoch=0,
            model=model,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            scaler=scaler,
            callbacks=self._get_callbacks(cfg, run_dir, run),
        )

        train(
            state=state,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            loss_fn=loss_fn,
            train_tracker=train_tracker,
            val_tracker=val_tracker,
            epochs=cfg.epochs,
            device=cfg.device,
        )
