from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset
from tqdm import tqdm

from tactex.configs.data import PresplitDataConfig
from tactex.evaluation.config import ReconstructionEvalConfig
from tactex.evaluation.manager import EvalManager, Scores
from tactex.evaluation.rays import FixedRays
from tactex.reconstruction.config import ModelConfig
from tactex.reconstruction.manager import ModelManager
from tactex.reconstruction.metrics import BoundaryF1Metric
from tactex.training.checkpoints import resolve_checkpoint


def iou_per_shape(occupied: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """IoU of every shape in a boolean batch `(B, 1, H, W)`; two empty grids score 1."""
    intersection: torch.Tensor = (occupied & target).sum(dim=(1, 2, 3))
    union: torch.Tensor = (occupied | target).sum(dim=(1, 2, 3))
    return torch.where(union == 0, 1.0, intersection / union.clamp(min=1))


class ReconstructionEvalManager(EvalManager[ReconstructionEvalConfig]):
    """Scores reconstruction models on the same shapes and rays.

    Saves `iou` and `boundary_f1` with shape `(ray types, ray counts, shapes)`.
    """

    FREE_FIELDS: ClassVar[set[str]] = EvalManager.FREE_FIELDS | {"models"}

    def _checkpoints(self) -> dict[str, Path]:
        return {
            name: resolve_checkpoint(path, kind="reconstruction")
            for name, path in self.config.models.items()
        }

    def _evaluate(self, name: str, checkpoint: Path, dataset: ConcatDataset) -> Scores:
        for warning in self._data_warnings(checkpoint):
            print(f"Warning: {name} {warning}")
        threshold: float = self._threshold(name, checkpoint)
        model: torch.nn.Module = ModelManager(ModelConfig(ckpt_path=checkpoint)).build()
        model.to(self.config.device).eval()

        cfg: ReconstructionEvalConfig = self.config
        shape: tuple[int, int, int] = (len(cfg.rays), len(cfg.ray_counts), len(dataset))
        iou: np.ndarray = np.empty(shape, dtype=np.float32)
        boundary_f1: np.ndarray = np.empty(shape, dtype=np.float32)
        batches: list[np.ndarray] = np.split(
            np.arange(len(dataset)), range(cfg.batch_size, len(dataset), cfg.batch_size)
        )
        with tqdm(total=len(cfg.rays) * len(batches), unit="batch") as progress:
            for r, ray_type in enumerate(cfg.rays):
                progress.set_description(ray_type)
                rays = FixedRays(
                    ray_type=ray_type,
                    num_shapes=len(dataset),
                    max_rays=cfg.ray_counts[-1],
                    resolution=cfg.data.resolution,
                    seed=cfg.seed,
                )
                for indices in batches:
                    grids: np.ndarray = np.stack([dataset[int(i)] for i in indices])
                    for c, num_rays in enumerate(cfg.ray_counts):
                        observations = rays.cast(grids, indices, num_rays)
                        iou[r, c, indices], boundary_f1[r, c, indices] = self._score(
                            model, observations, grids, threshold
                        )
                    progress.update()
        return {
            "iou": iou,
            "boundary_f1": boundary_f1,
            "rays": np.array(cfg.rays),
            "ray_counts": np.array(cfg.ray_counts),
            "threshold": np.array(threshold),
        }

    @torch.inference_mode()
    def _score(
        self,
        model: torch.nn.Module,
        observations: np.ndarray,
        grids: np.ndarray,
        threshold: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        device: torch.device = self.config.device
        x: torch.Tensor = torch.from_numpy(observations).to(device, torch.float32)
        target: torch.Tensor = torch.from_numpy(grids[:, None]).to(device)
        # Same precision as validation during training.
        with torch.autocast("cuda", torch.float16, enabled=device.type == "cuda"):
            logits: torch.Tensor = model(x)
        probs: torch.Tensor = logits.float().sigmoid()
        iou: torch.Tensor = iou_per_shape(probs > threshold, target)
        f1: torch.Tensor = BoundaryF1Metric().f1_per_shape(probs, target, (threshold,))
        return iou.cpu().numpy(), f1[:, 0].cpu().numpy()

    def _threshold(self, name: str, checkpoint: Path) -> float:
        if self.config.threshold is not None:
            return self.config.threshold
        state: dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metrics = state.get("metrics")
        if not isinstance(metrics, dict) or "val/best_threshold" not in metrics:
            raise ValueError(
                f"The checkpoint of {name} has no best threshold. Set 'threshold'."
            )
        return float(metrics["val/best_threshold"])

    def _data_warnings(self, checkpoint: Path) -> list[str]:
        """Compare the evaluation data with the config saved next to the checkpoint."""
        config_path: Path = checkpoint.with_name("config.yaml")
        if not config_path.exists():
            return [f"has no {config_path}, so its training data is unknown."]
        data: dict = yaml.safe_load(config_path.read_text(encoding="utf-8"))["data"]
        trained: dict[str, int] = self._versions(data)
        evaluated: dict[str, int] = self._versions(
            self.config.data.model_dump(mode="json")
        )

        warnings: list[str] = []
        unseen: list[str] = [n for n in evaluated if n not in trained]
        if unseen:
            warnings.append(f"was not trained on: {', '.join(unseen)}")
        other: list[str] = [
            f"{n} (v{trained[n]} instead of v{v})"
            for n, v in evaluated.items()
            if n in trained and trained[n] != v
        ]
        if other:
            warnings.append(f"was trained on another version of: {', '.join(other)}")
        if data["resolution"] != self.config.data.resolution:
            warnings.append(f"was trained at resolution {data['resolution']}.")
        return warnings

    @staticmethod
    def _versions(data: dict) -> dict[str, int]:
        """Version of every dataset in a dumped data config."""
        if data["type"] == PresplitDataConfig.model_fields["type"].default:
            return {ref["name"]: ref["version"] for ref in data["datasets"]}
        names = [data["name"]] if isinstance(data["name"], str) else data["name"]
        return dict.fromkeys(names, data["version"])
