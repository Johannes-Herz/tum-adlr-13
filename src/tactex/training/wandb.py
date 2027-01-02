import os
from typing import Any, Literal, Self

import wandb
from pydantic import SecretStr

from tactex.settings import get_settings


def load_run_config(entity: str, project: str, run_id: str) -> dict[str, Any]:
    """Download the config of a run, without the dotted keys that sweeps add."""
    WandBRun.login()
    config: dict[str, Any] = wandb.Api().run(f"{entity}/{project}/{run_id}").config
    return {k: v for k, v in config.items() if "." not in k and not k.startswith("_")}


class WandBRun:
    """Context manager that owns one wandb run: init on creation, finish on exit."""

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
        if os.environ.get("WANDB_MODE", "online") == "offline":
            print("Warning: WANDB_MODE=offline, so nothing will be logged online.")

        self.login()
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

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.run.finish()

    @staticmethod
    def login() -> None:
        key: SecretStr | None = get_settings().wandb_key
        if key is not None:
            wandb.login(key=key.get_secret_value())

    def skip(self, reason: str) -> None:
        """Mark this run as skipped (e.g. invalid sweep config)."""
        print(f"Skipping run: {reason}")
        self.run.summary["skipped"] = True
        self.run.summary["skip_reason"] = reason
        self.run.tags = (*self.run.tags, "skipped")
