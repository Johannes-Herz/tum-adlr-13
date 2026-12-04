from typing import Any, Literal

from pydantic import Field

from tactex.configs.file import FileConfig


class WandBConfig(FileConfig):
    """Configuration for WandB logging."""

    entity: str = Field(required=True)
    project: str = Field(required=True)
    run_id: str | None = Field(default=None)
    run_name: str | None = Field(default=None)


class SweepConfig(FileConfig):
    """Configuration for hyperparameter sweeps."""

    method: Literal["random", "bayes"] = Field(default="random")
    parameters: dict[str, Any] = Field(default_factory=dict)
    early_terminate: bool = Field(default=False)
    metric: str = Field(default="val/iou_occ")
    goal: Literal["minimize", "maximize"] = Field(default="maximize")
    num_runs: int = Field(default=5, gt=0)
    min_iter: int = Field(default=1, gt=0)

    def to_wandb_sweep(self) -> dict[str, Any]:
        """Convert to a WandB sweep configuration dictionary."""
        sweep_config: dict[str, Any] = {
            "method": self.method,
            "parameters": self.parameters,
        }
        if self.early_terminate:
            sweep_config["early_terminate"] = {
                "type": "hyperband",
                "min_iter": self.min_iter,
            }
        if self.metric:
            sweep_config["metric"] = {"name": self.metric, "goal": self.goal}

        return sweep_config
