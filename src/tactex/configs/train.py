from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Literal, Self

import torch
from pydantic import (
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from tactex.configs.data import DataConfig
from tactex.configs.file import FileConfig
from tactex.configs.wandb import SweepConfig, WandBConfig


class TrainConfig(ABC, FileConfig):
    """Configuration for the training process."""

    KIND: ClassVar[Literal["reconstruction", "rl"]]

    name: str | None = None
    seed: int = Field(default=42, ge=0)
    device: torch.device = Field(
        default_factory=lambda: torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )
    ckpt_every: int = Field(default=1, ge=0)
    ckpt_path: Path | None = None
    data: DataConfig
    wandb: WandBConfig | None = None
    sweep: SweepConfig | None = None

    @field_validator("device", mode="before")
    @classmethod
    def _parse_device(cls, v):
        if isinstance(v, str):
            return torch.device(v)
        return v

    @field_serializer("device")
    def _dump_device(self, v: torch.device) -> str:
        return str(v)

    @model_validator(mode="after")
    @abstractmethod
    def _default_name(self) -> Self:
        """Set a default name for the training run if none is provided."""

    @classmethod
    def from_wandb(cls, entity: str, project: str, wandb_id: str) -> Self:
        """Load configuration from a WandB run."""
        import wandb

        run: wandb.Run = wandb.Api().run(f"{entity}/{project}/{wandb_id}")
        config: dict = {
            k: v
            for k, v in run.config.items()
            if "." not in k and not k.startswith("_")
        }
        return cls.model_validate(config)
