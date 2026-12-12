import gc
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import ConcatDataset, Dataset
from torchmetrics import MetricCollection

from tactex.data.datasets import build_dataset
from tactex.manager import ModuleManager
from tactex.reconstruction.callbacks import (
    Checkpointer,
    EarlyStopping,
    TrainState,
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
    build_dataloader,
)
from tactex.reconstruction.metrics import build_metrics, build_trackers
from tactex.reconstruction.registry import LOSSES, LR_SCHEDULERS, MODELS, OPTIMIZERS
from tactex.reconstruction.training import train
from tactex.settings import TEST_SEED, VAL_SEED, get_settings
from tactex.training.manager import TrainManager as BaseTrainManager
from tactex.training.wandb import WandBRun


class ModelManager(ModuleManager[ModelConfig]):
    def build(self, config: ModelConfig | None = None) -> torch.nn.Module:
        cfg: ModelConfig = self._resolve_config(config)
        checkpoint: dict | None = None
        if cfg.ckpt_path is not None:
            ckpt_path: Path = self._resolve_checkpoint(cfg.ckpt_path)
            checkpoint: dict = torch.load(
                f=ckpt_path, map_location="cpu", weights_only=False
            )
            cfg = ModelConfig.model_validate(checkpoint["model_config"])

        model_cls: type[torch.nn.Module] = MODELS.get(cfg.type)
        if model_cls is None:
            raise ValueError(f"Unsupported model type: {cfg.type}")

        factory: Callable[..., torch.nn.Module] = (
            model_cls if cfg.widths is not None else model_cls.from_depth
        )
        model: torch.nn.Module = factory(**self.extract_kwargs(factory, cfg))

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
    def build(
        self, model: torch.nn.Module, config: OptimizerConfig | None = None
    ) -> torch.optim.Optimizer:
        cfg: OptimizerConfig = self._resolve_config(config)
        cls = OPTIMIZERS.get(cfg.type)
        if cls is None:
            raise ValueError(f"Unsupported optimizer type: {cfg.type}")
        return cls(model.parameters(), **self.extract_kwargs(cls, cfg))


class LRSchedulerManager(ModuleManager[LRSchedulerConfig]):
    def build(
        self, optimizer: torch.optim.Optimizer, config: LRSchedulerConfig | None = None
    ) -> torch.optim.lr_scheduler._LRScheduler | None:
        cfg: LRSchedulerConfig = self._resolve_config(config)
        cls = LR_SCHEDULERS.get(cfg.type)
        return (
            cls(optimizer, **self.extract_kwargs(cls, cfg)) if cls is not None else None
        )


class DataManager(ModuleManager[DataConfig]):
    def __init__(self, config: DataConfig):
        super().__init__(config)
        self._dataset_cache: dict[tuple, ConcatDataset | Dataset] = {}

    @classmethod
    def _build_dataloader(
        cls,
        dataset: ConcatDataset | Dataset,
        cfg: DataConfig,
        seed: int,
        split: Literal["train", "val", "test"] = "train",
    ) -> torch.utils.data.DataLoader:
        return build_dataloader(
            dataset=dataset,
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            resolution=cfg.resolution,
            max_rays=cfg.max_rays,
            name=f"{split}.dataloader",
            seed=seed,
            num_workers=cfg.num_workers,
            optimized=True,
            per_process=(split == "train"),
        )

    def _get_dataset(
        self, cfg: DataConfig, split: Literal["train", "val", "test"]
    ) -> ConcatDataset | Dataset:
        cache_key: tuple = (
            split,
            cfg.model_dump_json(include={"datasets", "resolution", "in_memory"}),
        )

        if cache_key not in self._dataset_cache:
            self._dataset_cache[cache_key] = build_dataset(config=cfg, split=split)
        return self._dataset_cache[cache_key]

    def clear_cache(self) -> None:
        """Clear the dataset cache to free up memory."""
        self._dataset_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def build(
        self,
        seed: int,
        splits: tuple[Literal["train", "val", "test"], ...] | None = (
            "train",
            "val",
            "test",
        ),
        config: DataConfig | None = None,
    ) -> tuple:
        cfg: DataConfig = self._resolve_config(config)
        seeds: dict[Literal["train", "val", "test"], int | None] = {
            "train": seed,
            "val": VAL_SEED,
            "test": TEST_SEED,
        }
        return tuple(
            self._build_dataloader(
                self._get_dataset(cfg, split), cfg=cfg, seed=seeds[split], split=split
            )
            for split in splits
        )


class LossManager(ModuleManager[LossConfig]):
    def build(self, config: LossConfig | None = None) -> torch.nn.Module:
        cfg: LossConfig = self._resolve_config(config)
        cls = LOSSES.get(cfg.type)
        if cls is None:
            raise ValueError(f"Unsupported loss type: {cfg.type}")
        return cls(**self.extract_kwargs(cls, cfg))


class MetricManager(ModuleManager[MetricConfig]):
    def build(
        self, config: MetricConfig | None = None, loss_fn: torch.nn.Module | None = None
    ) -> MetricCollection:
        cfg: MetricConfig = self._resolve_config(config)
        return build_metrics(
            loss_fn=loss_fn,
            threshold=cfg.threshold,
            metrics=cfg.names,
        )


class TrainManager(BaseTrainManager[TrainConfig]):
    def __init__(self, config: TrainConfig):
        super().__init__(config)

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
