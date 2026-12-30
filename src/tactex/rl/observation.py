from typing import NotRequired, TypedDict

import gymnasium as gym
import numpy as np

from tactex.rl.state import TactexState


class Observation(TypedDict):
    traversal_grids: np.ndarray
    predictions: np.ndarray
    uncertainties: np.ndarray
    progress: NotRequired[np.ndarray]


class ObservationMapper:
    def __init__(self, resolution: int, include_progress: bool = True):
        self.resolution: int = resolution
        self.include_progress = include_progress

    @property
    def space(self) -> gym.spaces.Box:
        space = gym.spaces.Dict(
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
            }
        )
        if self.include_progress:
            space["progress"] = gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32,
            )
        return space

    def from_state(self, state: TactexState) -> Observation:
        obs: Observation = {
            "traversal_grids": state.traversal_grids.astype(np.float32),
            "predictions": state.predictions.astype(np.float32),
            "uncertainties": (
                4.0 * state.predictions * (1.0 - state.predictions)
            ).astype(np.float32),
        }
        if self.include_progress:
            obs["progress"] = np.full(
                (state.batch_size, 1),
                state.step / state.max_steps,
                dtype=np.float32,
            )
        return obs
