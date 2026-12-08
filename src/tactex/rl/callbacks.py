import numpy as np
import wandb
from stable_baselines3.common.callbacks import BaseCallback

from tactex.rl.env import TactexEnv


class SB3WandBVideoCallback(BaseCallback):
    """Callback for logging videos of the agent's performance during training."""

    def __init__(
        self,
        eval_env: TactexEnv,
        every_n_steps: int = 1_000,
        fps: int = 4,
        deterministic: bool = True,
    ):
        super().__init__()
        self.eval_env: TactexEnv = eval_env
        self.every_n_steps: int = every_n_steps
        self.fps: int = fps
        self.deterministic: bool = deterministic

    def _on_step(self) -> bool:
        if wandb.run is None:
            return True
        if self.n_calls % self.every_n_steps != 0:
            return True

        obs, _ = self.eval_env.reset(
            indices=np.zeros(self.eval_env.num_envs, dtype=int)
        )
        frames: list[np.ndarray] = []
        done: bool = False
        while not done:
            action, _ = self.model.predict(obs, deterministic=self.deterministic)
            obs, _, terminated, truncated, _ = self.eval_env.step(action)
            done = bool(terminated[0]) or bool(truncated[0])
            frame: np.ndarray = self.eval_env.render()
            if frame is not None:
                frames.append(frame)

        # (T, H, W, C) -> (T, C, H, W) uint8
        video: np.ndarray = np.transpose(np.stack(frames, axis=0), (0, 3, 1, 2))
        wandb.log(
            {"eval/rollout": wandb.Video(video, fps=self.fps, format="gif")},
        )
        return True
