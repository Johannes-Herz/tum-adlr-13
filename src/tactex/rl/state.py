from dataclasses import dataclass
from typing import Self

import numpy as np

from tactex.typing import (
    OccupancyGrid2D,
    RayAngleHistoryDeg2D,
    RayAnglesDeg2D,
    RayContactHistory2D,
    TraversalGrid2D,
)


@dataclass
class TactexState:
    occupancy_grids: OccupancyGrid2D
    traversal_grids: TraversalGrid2D
    predictions: np.ndarray
    step: int
    max_steps: int
    ray_angles_deg: RayAngleHistoryDeg2D  # Only [:, :step] is filled.
    ray_contact_points: RayContactHistory2D

    def update(
        self, traversal_grids: TraversalGrid2D, angles_deg: RayAnglesDeg2D
    ) -> None:
        if traversal_grids.shape != self.traversal_grids.shape:
            raise ValueError(
                f"Shape mismatch: {traversal_grids.shape} vs {self.traversal_grids.shape}"
            )

        # Record this ray's hit before merging it with earlier observations.
        env_ids, x, y = np.nonzero(traversal_grids[:, 0, :, :])
        self.ray_contact_points[env_ids, self.step, :] = np.column_stack((x, y))

        self.traversal_grids[:, 0, ...] = (
            self.traversal_grids[:, 0, ...] | traversal_grids[:, 0, ...]
        )
        self.traversal_grids[:, 1, ...] = ~self.traversal_grids[:, 0, ...] & (
            self.traversal_grids[:, 1, ...] | traversal_grids[:, 1, ...]
        )
        self.traversal_grids[:, 2, ...] = ~(
            self.traversal_grids[:, 0, ...] | self.traversal_grids[:, 1, ...]
        )
        self.ray_angles_deg[:, self.step, :] = angles_deg
        self.step += 1

    def copy(self) -> Self:
        return TactexState(
            occupancy_grids=self.occupancy_grids,
            traversal_grids=self.traversal_grids.copy(),
            predictions=self.predictions.copy(),
            step=self.step,
            max_steps=self.max_steps,
            ray_angles_deg=self.ray_angles_deg,
            ray_contact_points=self.ray_contact_points,
        )

    @property
    def batch_size(self) -> int:
        return self.traversal_grids.shape[0]
