from dataclasses import dataclass
from typing import Self

import numpy as np

from tactex.typing import OccupancyGrid2D, TraversalGrid2D


@dataclass
class TactexState:
    occupancy_grids: OccupancyGrid2D
    traversal_grids: TraversalGrid2D
    predictions: np.ndarray
    step: int
    max_steps: int

    def update(self, traversal_grids: TraversalGrid2D) -> None:
        if traversal_grids.shape != self.traversal_grids.shape:
            raise ValueError(
                f"Shape mismatch: {traversal_grids.shape} vs {self.traversal_grids.shape}"
            )

        self.traversal_grids[:, 0, ...] = (
            self.traversal_grids[:, 0, ...] | traversal_grids[:, 0, ...]
        )
        self.traversal_grids[:, 1, ...] = ~self.traversal_grids[:, 0, ...] & (
            self.traversal_grids[:, 1, ...] | traversal_grids[:, 1, ...]
        )
        self.traversal_grids[:, 2, ...] = ~(
            self.traversal_grids[:, 0, ...] | self.traversal_grids[:, 1, ...]
        )
        self.step += 1

    def copy(self) -> Self:
        return TactexState(
            occupancy_grids=self.occupancy_grids,
            traversal_grids=self.traversal_grids.copy(),
            predictions=self.predictions.copy(),
            step=self.step,
            max_steps=self.max_steps,
        )

    def to_observation(self) -> dict[str, OccupancyGrid2D]:
        return {
            "traversal_grids": self.traversal_grids,
            "predictions": self.predictions,
        }
