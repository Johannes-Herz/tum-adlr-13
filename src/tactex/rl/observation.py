from typing import TypedDict

import gymnasium as gym
import numpy as np

from tactex.rl.state import TactexState


class Observation(TypedDict):
    traversal_grids: np.ndarray
    predictions: np.ndarray
    uncertainties: np.ndarray
    progress: np.ndarray


class ObservationMapper:
    def __init__(self, resolution: int):
        self.resolution: int = resolution

    @property
    def space(self) -> gym.spaces.Box:
        return gym.spaces.Dict(
            spaces={
                "traversal_grids": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(3, self.resolution, self.resolution),
                    dtype=np.float32,
                ),
                "predictions": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1, self.resolution, self.resolution),
                    dtype=np.float32,
                ),
                "uncertainties": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1, self.resolution, self.resolution),
                    dtype=np.float32,
                ),
                "progress": gym.spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        )

    def from_state(self, state: TactexState) -> Observation:
        return {
            "traversal_grids": state.traversal_grids.astype(np.float32),
            "predictions": state.predictions.astype(np.float32),
            "uncertainties": (
                4.0 * state.predictions * (1.0 - state.predictions)
            ).astype(np.float32),
            "progress": np.full(
                (state.batch_size, 1),
                state.step / state.max_steps,
                dtype=np.float32,
            ),
        }
