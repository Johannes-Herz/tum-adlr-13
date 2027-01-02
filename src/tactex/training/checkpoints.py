import tempfile
from pathlib import Path
from typing import Literal

import wandb
import yaml

from tactex.settings import get_settings
from tactex.training.wandb import WandBRun, load_run_config

type ModelKind = Literal["reconstruction", "rl"]

WANDB_PREFIX: str = "wandb://"
_SUFFIXES: dict[ModelKind, str] = {"reconstruction": ".pt", "rl": ".zip"}


def run_dir(kind: ModelKind, group: str, run_id: str, root: Path | None = None) -> Path:
    """<root>/<kind>/<group>/<run_id>; group is the wandb project, root defaults to models_root."""
    return (root or get_settings().models_root) / kind / group / run_id


def artifact_name(run_id: str) -> str:
    """Name of the wandb artifact holding a run's checkpoints (both kinds)."""
    return f"checkpoint-{run_id}.pt"


def resolve_checkpoint(path: str | Path, kind: ModelKind) -> Path:
    """Return the local file for a checkpoint path or wandb reference.

    'wandb://<entity>/<project>/<run_id>:<alias>' is only downloaded if it is not
    already in the run directory, which is the one local training saves to. The run's
    training config is saved next to it as config.yaml, as in local training.
    Relative paths resolve against models_root.
    """
    if isinstance(path, str) and path.startswith(WANDB_PREFIX):
        return _resolve_wandb(path, kind)

    path = get_settings().models_root / path  # absolute paths stay unchanged
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    return path


def _resolve_wandb(ref: str, kind: ModelKind) -> Path:
    run_path, _, alias = ref.removeprefix(WANDB_PREFIX).partition(":")
    parts: list[str] = run_path.split("/")
    if len(parts) != 3 or not all(parts) or not alias:
        raise ValueError(
            f"Expected 'wandb://<entity>/<project>/<run_id>:<alias>', got {ref!r}"
        )
    entity, project, run_id = parts

    target: Path = run_dir(kind, project, run_id) / f"{alias}{_SUFFIXES[kind]}"
    if target.exists():
        return target

    WandBRun.login()
    artifact = wandb.Api().artifact(
        f"{entity}/{project}/{artifact_name(run_id)}:{alias}"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    # Download next to the target and move, so a partial file is never reused.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".download-") as tmp:
        artifact.download(root=tmp)
        downloaded: Path = Path(tmp) / target.name
        if not downloaded.exists():
            raise FileNotFoundError(f"{ref} does not contain {target.name}")
        config_path: Path = target.parent / "config.yaml"
        if not config_path.exists():
            config: dict = load_run_config(entity, project, run_id)
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
            )
        downloaded.replace(target)
    return target
