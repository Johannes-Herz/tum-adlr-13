import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml
from torch.utils.data import ConcatDataset

from tactex.data.datasets import build_dataset
from tactex.evaluation.config import _EvalConfigBase

type Scores = dict[str, np.ndarray]


def _fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class EvalManager[TConfig: _EvalConfigBase](ABC):
    """Shared evaluation flow: find the models, evaluate what is missing, save it.

    Results are saved next to each checkpoint, together with the settings:
    `<model folder>/evaluations/<config.name>/<checkpoint name>.npz`.
    """

    # Fields that may change without making results incomparable.
    FREE_FIELDS: ClassVar[set[str]] = {"batch_size", "device"}

    def __init__(self, config: TConfig):
        self.config: TConfig = config

    def run(self) -> None:
        checkpoints: dict[str, Path] = self._checkpoints()
        missing: list[str] = []
        for name, checkpoint in checkpoints.items():
            if self._is_done(name, checkpoint):
                print(f"{name}: already evaluated")
            else:
                missing.append(name)
        if not missing:
            return

        dataset: ConcatDataset = build_dataset(self.config.data, self.config.split)
        categories: np.ndarray = np.repeat(
            self.config.categories, [len(d) for d in dataset.datasets]
        )
        for i, name in enumerate(missing, start=1):
            print(f"=== [{i}/{len(missing)}] {name}", flush=True)
            checkpoint: Path = checkpoints[name]
            fingerprint: str = _fingerprint(checkpoint)
            scores: Scores = self._evaluate(name, checkpoint, dataset)
            self._save(
                self.result_path(checkpoint),
                scores | {"category": categories, "checkpoint": np.array(fingerprint)},
            )

    @abstractmethod
    def _checkpoints(self) -> dict[str, Path]:
        """Name and local checkpoint of everything that is compared."""

    @abstractmethod
    def _evaluate(self, name: str, checkpoint: Path, dataset: ConcatDataset) -> Scores:
        """Score one checkpoint on all shapes, in the order of `dataset`."""

    def result_path(self, checkpoint: Path) -> Path:
        folder: Path = checkpoint.parent / "evaluations" / self.config.name
        return folder / f"{checkpoint.stem}.npz"

    def _settings(self) -> dict[str, Any]:
        return self.config.model_dump(mode="json", exclude=self.FREE_FIELDS)

    def _is_done(self, name: str, checkpoint: Path) -> bool:
        """Whether a result of this checkpoint with the same settings exists."""
        path: Path = self.result_path(checkpoint)
        settings_path: Path = path.with_name("config.yaml")
        if settings_path.exists():
            saved: dict = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
            current: dict = self._settings()
            changed: list[str] = sorted(
                k for k in saved | current if saved.get(k) != current.get(k)
            )
            if changed:
                raise ValueError(
                    f"{name} was already evaluated as '{self.config.name}' with other "
                    f"settings ({', '.join(changed)}). Use a new name or delete "
                    f"{path.parent}."
                )
        if not path.exists():
            return False
        with np.load(path) as result:
            unchanged: bool = str(result["checkpoint"]) == _fingerprint(checkpoint)
        if not unchanged:
            print(f"{name}: the checkpoint has changed, so it is evaluated again")
        return unchanged

    def _save(self, path: Path, scores: Scores) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name("config.yaml").write_text(
            yaml.safe_dump(self._settings(), sort_keys=False), encoding="utf-8"
        )
        temporary: Path = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, **scores)
        temporary.replace(path)
        print(f"Saved {path}")
