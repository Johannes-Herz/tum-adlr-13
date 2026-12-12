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
    ray_angles_deg: np.ndarray | None = None
    ray_contact_points: np.ndarray | None = None

    def update(self, traversal_grids: TraversalGrid2D) -> None:
        if traversal_grids.shape != self.traversal_grids.shape:
            raise ValueError(
                f"Shape mismatch: {traversal_grids.shape} vs {self.traversal_grids.shape}"
            )

        # Record one contact per ray, even for cells observed by an earlier ray.
        # Misses keep the sentinel.
        contacts = np.full((self.batch_size, 1, 2), -1, dtype=np.intp)
        env_ids, x, y = np.nonzero(traversal_grids[:, 0])
        contacts[env_ids, 0] = np.column_stack((x, y))
        if self.ray_contact_points is None:
            self.ray_contact_points = contacts
        else:
            self.ray_contact_points = np.concatenate(
                [self.ray_contact_points, contacts], axis=1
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
            ray_angles_deg=(
                None if self.ray_angles_deg is None else self.ray_angles_deg.copy()
            ),
            ray_contact_points=(
                None
                if self.ray_contact_points is None
                else self.ray_contact_points.copy()
            ),
        )

    @property
    def batch_size(self) -> int:
        return self.traversal_grids.shape[0]
