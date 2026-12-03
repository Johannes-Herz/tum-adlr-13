import numpy as np
from tqdm.auto import tqdm

from tactex.shapes.primitives.config import GridConfig, PrimitiveConfig
from tactex.shapes.primitives.grid import (
    rasterize,
    sdf_to_occupancy,
)
from tactex.shapes.primitives.sampling import SampleFunction, SampleParams
from tactex.typing import (
    OccupancyGrid2D,
    SDFGrid2D,
    SignedDistanceFunction,
    SignedDistanceFunctionBuilder,
)


def generate(
    primitive_config: PrimitiveConfig,
    grid_config: GridConfig,
    sdf_builder: SignedDistanceFunctionBuilder,
    sample_fn: SampleFunction,
    rng: np.random.Generator,
    batch_size: int = 512,
    return_sdf: bool | None = None,
) -> tuple[OccupancyGrid2D, SDFGrid2D | None, SampleParams]:
    if return_sdf is None:
        return_sdf = grid_config.resolution <= 128

    sample_params: SampleParams = sample_fn(
        primitive_config=primitive_config, grid_config=grid_config, rng=rng
    )
    num_samples: int = len(next(iter(sample_params.values())))
    res: int = grid_config.resolution

    occupancy_grids: OccupancyGrid2D = np.empty((num_samples, res, res), dtype=bool)
    sdf_grids: SDFGrid2D | None = (
        np.empty((num_samples, res, res), dtype=np.float32) if return_sdf else None
    )

    for start in tqdm(
        range(0, num_samples, batch_size),
        leave=False,
        desc=f"Generating {primitive_config.primitive}",
    ):
        end: int = min(start + batch_size, num_samples)
        batch_params: SampleParams = {
            key: value[start:end] for key, value in sample_params.items()
        }
        sdf: SignedDistanceFunction = sdf_builder(**batch_params)
        batch_sdf: SDFGrid2D = rasterize(sdf=sdf, grid_config=grid_config)
        occupancy_grids[start:end] = sdf_to_occupancy(sdf_grids=batch_sdf)
        if sdf_grids is not None:
            sdf_grids[start:end] = batch_sdf.astype(np.float32)

    return occupancy_grids, sdf_grids, sample_params
