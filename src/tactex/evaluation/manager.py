import csv
import hashlib
import traceback
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml
from torch.utils.data import ConcatDataset

from tactex.data.datasets import build_dataset
from tactex.evaluation.config import _EvalConfigBase
from tactex.settings import get_settings
from tactex.training.checkpoints import WANDB_PREFIX, resolve_checkpoint

type Scores = dict[str, np.ndarray]


def _fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class EvalManager[TConfig: _EvalConfigBase](ABC):
    """Shared evaluation flow: find the models, evaluate what is missing, save it.

    Results are saved in the evaluations root, in the same folders as the models:
    `<kind>/<project>/<run id>/<config.name>/`, with the settings (`config.yaml`), the
    averages per category (`scores.csv`) and the scores per shape (`best.npz`).
    """

    # Fields that may change without making results incomparable.
    FREE_FIELDS: ClassVar[set[str]] = {"batch_size", "device"}
    # Scores of shape (ray types, ray counts, shapes) that are averaged in scores.csv.
    METRICS: ClassVar[tuple[str, ...]]

    def __init__(self, config: TConfig):
        self.config: TConfig = config
        self.models_dir: Path = (get_settings().models_root / config.kind).resolve()
        self.results_dir: Path = get_settings().evaluations_root / config.kind

    def run(self, models: list[str], force: bool = False) -> None:
        """Evaluate the best checkpoint of every model.

        Args:
            models: Run folders, folders containing runs, or wandb references. Paths are
                relative to the models of this kind or to the working directory.
            force: Evaluate again, even if there is a result already.
        """
        self._check_settings()
        missing: list[Path] = []
        for checkpoint in self._find_checkpoints(models):
            if not force and self._is_done(checkpoint):
                print(f"{self._label(checkpoint)}: already evaluated")
            else:
                missing.append(checkpoint)
        if not missing:
            return

        dataset: ConcatDataset = build_dataset(self.config.data, self.config.split)
        categories: np.ndarray = np.repeat(
            self.config.categories, [len(d) for d in dataset.datasets]
        )
        failed: list[str] = []
        for i, checkpoint in enumerate(missing, start=1):
            label: str = self._label(checkpoint)
            print(f"=== [{i}/{len(missing)}] {label}", flush=True)
            try:
                fingerprint: str = _fingerprint(checkpoint)
                scores: Scores = self._evaluate(checkpoint, dataset)
                scores |= {"category": categories, "checkpoint": np.array(fingerprint)}
                self._save(checkpoint, scores)
            except Exception:  # noqa: BLE001 - keep evaluating the other models
                traceback.print_exc()
                failed.append(label)
        if failed:
            raise SystemExit(f"Failed: {', '.join(failed)}")

    @abstractmethod
    def _evaluate(self, checkpoint: Path, dataset: ConcatDataset) -> Scores:
        """Score one checkpoint on all shapes, in the order of `dataset`."""

    def result_dir(self, checkpoint: Path) -> Path:
        run: Path = checkpoint.parent.relative_to(self.models_dir)
        return self.results_dir / run / self.config.name

    def _find_checkpoints(self, models: list[str]) -> list[Path]:
        checkpoints: dict[Path, None] = {}  # ordered, without duplicates
        for model in models:
            if model.startswith(WANDB_PREFIX):
                if not model.endswith(":best"):
                    raise ValueError(f"Only ':best' can be evaluated, got {model}")
                path: Path = resolve_checkpoint(model, self.config.kind)
                checkpoints[path.resolve()] = None
                continue
            folder: Path = (self.models_dir / model).resolve()
            if not folder.exists():
                folder = Path(model).resolve()
            if not folder.is_relative_to(self.models_dir):
                raise FileNotFoundError(f"No model '{model}' in {self.models_dir}")
            found: list[Path] = sorted(folder.rglob("best.pt"))
            if not found:
                raise FileNotFoundError(f"No best.pt in {folder}")
            checkpoints |= dict.fromkeys(found)
        return list(checkpoints)

    @staticmethod
    def _model_name(checkpoint: Path) -> str:
        """Name from the training config, or the run id if there is none."""
        path: Path = checkpoint.with_name("config.yaml")
        config: dict = (
            yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
        )
        return config.get("name") or checkpoint.parent.name

    def _label(self, checkpoint: Path) -> str:
        return f"{self._model_name(checkpoint)} ({checkpoint.parent.name})"

    def _settings(self) -> dict[str, Any]:
        return self.config.model_dump(mode="json", exclude=self.FREE_FIELDS)

    def _check_settings(self) -> None:
        """All results with the same name must have the same settings."""
        current: dict = self._settings()
        for path in self.results_dir.rglob(f"{self.config.name}/config.yaml"):
            saved: dict = yaml.safe_load(path.read_text(encoding="utf-8"))
            changed: list[str] = sorted(
                k for k in saved | current if saved.get(k) != current.get(k)
            )
            if changed:
                raise ValueError(
                    f"'{self.config.name}' was already used with other settings "
                    f"({', '.join(changed)}), see {path}. Use a new name or delete the "
                    "old results."
                )

    def _is_done(self, checkpoint: Path) -> bool:
        """Whether there is a complete result of exactly this checkpoint."""
        folder: Path = self.result_dir(checkpoint)
        path: Path = folder / "best.npz"
        if not path.exists() or not (folder / "scores.csv").exists():
            return False
        with np.load(path) as result:
            unchanged: bool = str(result["checkpoint"]) == _fingerprint(checkpoint)
        if not unchanged:
            print(f"{self._label(checkpoint)}: best.pt has changed")
        return unchanged

    def _save(self, checkpoint: Path, scores: Scores) -> None:
        folder: Path = self.result_dir(checkpoint)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.yaml").write_text(
            yaml.safe_dump(self._settings(), sort_keys=False), encoding="utf-8"
        )
        rows: list[dict[str, Any]] = self._average(scores)
        run: dict[str, str] = {
            "model": self._model_name(checkpoint),
            "run_id": checkpoint.parent.name,
        }
        with (folder / "scores.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[*run, *rows[0]])
            writer.writeheader()
            writer.writerows(run | row for row in rows)
        # Written last and moved, so an interrupted run never counts as done.
        temporary: Path = folder / "best.tmp"
        with temporary.open("wb") as file:
            np.savez_compressed(file, **scores)
        temporary.replace(folder / "best.npz")
        print(f"Saved {folder}")

    def _average(self, scores: Scores) -> list[dict[str, Any]]:
        """Mean scores per category, and 'average' with the same weight per category."""
        shapes: dict[str, np.ndarray] = {
            name: scores["category"] == name for name in self.config.categories
        }
        averaged: list[str] = [
            name for name in shapes if name not in self.config.exclude_from_average
        ]
        rows: list[dict[str, Any]] = []
        for r, rays in enumerate(scores["rays"]):
            for c, num_rays in enumerate(scores["ray_counts"]):
                key = {"rays": str(rays), "num_rays": int(num_rays)}
                means: dict[str, dict[str, float]] = {
                    name: {m: float(scores[m][r, c, mask].mean()) for m in self.METRICS}
                    for name, mask in shapes.items()
                }
                average: dict[str, float] = {
                    m: float(np.mean([means[name][m] for name in averaged]))
                    for m in self.METRICS
                }
                for name, values in [("average", average), *means.items()]:
                    rounded = {m: round(v, 5) for m, v in values.items()}
                    rows.append({"category": name} | key | rounded)
        return rows
