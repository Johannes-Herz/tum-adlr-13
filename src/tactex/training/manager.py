import gc
import json
import random
import subprocess
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
import wandb
from wandb.sdk.lib.runid import generate_id

from tactex.configs.train import TrainConfig
from tactex.training import checkpoints
from tactex.training.wandb import WandBRun


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainManager[TConfig: TrainConfig](ABC):
    """Shared training flow: wandb run, run directory, config.yaml, seeding, sweeps.

    Subclasses implement `_train`, which builds and trains everything from the
    config it receives (self.config for `train`, the sweep config per sweep run).
    """

    SYNC_TENSORBOARD: ClassVar[bool] = False

    def __init__(self, config: TConfig):
        self.config: TConfig = config
        self._sweep_run: int = 0  # number of the current sweep run

    def train(self) -> Any:
        with self._wandb_ctx() as run:
            try:
                return self._run(self.config, run)
            finally:
                self._cleanup()

    def sweep(self) -> None:
        if self.config.sweep is None or self.config.wandb is None:
            raise ValueError("A sweep needs both a 'sweep' and a 'wandb' config.")
        WandBRun.login()
        sweep: dict[str, Any] = self.config.sweep.to_wandb_sweep()
        sweep |= {
            "name": self.config.name,
            "project": self.config.wandb.project,
            "entity": self.config.wandb.entity,
        }
        sweep_id: str = wandb.sweep(
            sweep=sweep,
            project=self.config.wandb.project,
            entity=self.config.wandb.entity,
        )
        self._sweep_run = 0
        wandb.agent(
            sweep_id=sweep_id,
            function=self._sweep,
            count=self.config.sweep.num_runs,
            project=self.config.wandb.project,
            entity=self.config.wandb.entity,
        )

    def run_dir(self, cfg: TConfig, run_id: str) -> Path:
        """Same directory that a wandb:// reference to this run resolves to."""
        group: str = cfg.wandb.project if cfg.wandb is not None else cfg.data.label
        return checkpoints.run_dir(cfg.KIND, group, run_id, root=cfg.ckpt_path)

    @abstractmethod
    def _train(self, cfg: TConfig, run_dir: Path, run: WandBRun | None) -> Any:
        """Build all modules from `cfg` and train them; save checkpoints into `run_dir`."""

    def _saves_files(self, cfg: TConfig) -> bool:
        """Whether `_train` saves anything; otherwise no run directory is created."""
        return True

    def _run(self, cfg: TConfig, run: WandBRun | None) -> Any:
        run_id: str = run.run.id if run is not None else generate_id()
        run_dir: Path = self.run_dir(cfg, run_id)
        if self._saves_files(cfg):
            cfg.to_file(run_dir / "config.yaml")
            self._write_meta(run_dir)
        seed_everything(cfg.seed)
        return self._train(cfg, run_dir, run)

    def _sweep(self) -> None:
        """Train one sweep run; called by the W&B agent for every run."""
        self._sweep_run += 1
        with WandBRun(sync_tensorboard=self.SYNC_TENSORBOARD) as run:
            print(
                f"=== [{self._sweep_run}/{self.config.sweep.num_runs}] "
                f"Sweep run {run.run.name}",
                flush=True,
            )
            try:
                cfg: TConfig = self.config.with_overrides(dict(run.run.config))
            except (TypeError, ValueError) as e:
                run.skip(f"Invalid sweep config: {e}")
                return
            run.run.config.update(cfg.model_dump(mode="json"), allow_val_change=False)
            try:
                self._run(cfg, run)
            finally:
                self._cleanup()

    def _wandb_ctx(self) -> AbstractContextManager[WandBRun | None]:
        if self.config.wandb is None:
            return nullcontext(None)
        return WandBRun(
            entity=self.config.wandb.entity,
            project=self.config.wandb.project,
            id=self.config.wandb.run_id,
            name=self.config.wandb.run_name or self.config.name,
            config=self.config.model_dump(mode="json"),
            sync_tensorboard=self.SYNC_TENSORBOARD,
        )

    @staticmethod
    def _write_meta(run_dir: Path) -> None:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parent,
                check=False,
            ).stdout.strip()

        meta: dict[str, Any] = {
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @staticmethod
    def _cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
