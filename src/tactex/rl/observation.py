import gymnasium as gym
import numpy as np

from tactex.rl.state import TactexState


class ObservationMapper(gym.Space):
    def __init__(self, resolution: int):
        super().__init__(shape=(3, resolution, resolution), dtype=np.float32)
        self.resolution: int = resolution

    @property
    def space(self) -> gym.spaces.Box:
        return gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(5, self.resolution, self.resolution),
            dtype=np.float32,
        )

    def from_state(self, state: TactexState) -> np.ndarray:
        uncertainty: np.ndarray = 4.0 * state.predictions * (1.0 - state.predictions)
        grid = np.concatenate(
            [state.traversal_grids, state.predictions, uncertainty], axis=1
        ).astype(np.float32)
        return grid
