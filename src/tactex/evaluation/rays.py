from functools import lru_cache

import numpy as np

from tactex.evaluation.config import RayType
from tactex.rl.actions import AbsoluteAngleActionMapper
from tactex.rl.policy import TactexPolicy
from tactex.rl.registry import POLICIES, PolicyType
from tactex.sensing.raycasting_optimized import cast_rays_dda, sample_aimed_angles
from tactex.typing import OccupancyGrid2D, TraversalGrid2D


@lru_cache
def _policy_angles(policy: PolicyType, num_rays: int, resolution: int) -> np.ndarray:
    """Start and end angles that an RL baseline picks for `num_rays` rays, `(rays, 2)`.

    Only for policies that ignore the observation and do not act randomly.
    """
    if num_rays == 0:
        return np.empty((0, 2), dtype=np.float32)
    mapper = AbsoluteAngleActionMapper(resolution)
    baseline: TactexPolicy = POLICIES[policy](mapper, max_steps=num_rays)
    unused = {"traversal_grids": np.empty((1, 3, resolution, resolution))}
    actions: list[np.ndarray] = [baseline.act(unused) for _ in range(num_rays)]
    return mapper.to_angles(np.concatenate(actions))


class FixedRays:
    """The same rays for every model.

    Rays are drawn once for all shapes, so they only depend on the seed, the number of
    shapes and `max_rays`, and not on the batch size or the other ray types. More rays
    always include the previous ones, except for 'radial.uniform', which spaces its rays
    evenly for each number of rays. The radial rays come from the RL baselines of the same
    name, so changing those policies also changes the rays here.
    """

    def __init__(
        self,
        ray_type: RayType,
        num_shapes: int,
        max_rays: int,
        resolution: int,
        seed: int,
    ):
        self.ray_type: RayType = ray_type
        self.resolution: int = resolution
        self._angles: np.ndarray | None = None  # (shapes, rays, [start, end])

        rng: np.random.Generator = np.random.default_rng([seed, *ray_type.encode()])
        shape: tuple[int, int, int] = (num_shapes, max_rays, 2)
        if ray_type == "random":
            self._angles = rng.random(shape, dtype=np.float32) * np.float32(2 * np.pi)
        elif ray_type == "aimed":
            self._angles = sample_aimed_angles(
                num_shapes * max_rays, resolution, rng, random_fraction=0.0
            ).reshape(shape)
        elif ray_type not in ("radial.uniform", "radial.vandercorput"):
            raise ValueError(f"Unknown ray type: {ray_type}")

    def angles(self, indices: np.ndarray, num_rays: int) -> np.ndarray:
        """Start and end angles in radians, shape `(len(indices), num_rays, 2)`."""
        if self._angles is not None:
            return self._angles[indices, :num_rays]
        angles: np.ndarray = _policy_angles(self.ray_type, num_rays, self.resolution)
        return np.broadcast_to(angles, (len(indices), num_rays, 2))

    def cast(
        self, grids: OccupancyGrid2D, indices: np.ndarray, num_rays: int
    ) -> TraversalGrid2D:
        """What the first `num_rays` rays observe of the shapes at `indices`."""
        angles: np.ndarray = self.angles(indices, num_rays)
        half: float = self.resolution / 2
        points: np.ndarray = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        rays: np.ndarray = (half * np.sqrt(2) * points + half).astype(np.float32)
        return cast_rays_dda(occupancy_grids=grids, rays=rays)
