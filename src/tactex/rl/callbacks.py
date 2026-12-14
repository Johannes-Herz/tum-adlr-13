from pathlib import Path

import numpy as np
import wandb
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

from tactex.reconstruction.callbacks import Checkpointer
from tactex.rl.env import TactexEnv


class SB3Checkpointer(BaseCallback):
    """Saves latest.zip every n steps and at the end, best.zip whenever the
    EvalCallback finds a new best mean reward, and uploads both to wandb at the end.

    Must come after the EvalCallback in the callback list.
    """

    def __init__(
        self,
        eval_callback: EvalCallback,
        save_dir: Path,
        every_n_steps: int,
        save_to_wandb: bool,
    ) -> None:
        super().__init__()
        self.eval_callback: EvalCallback = eval_callback
        self.save_dir: Path = save_dir
        self.every_n_steps: int = every_n_steps
        self.save_to_wandb: bool = save_to_wandb
        self.best_mean_reward: float = -np.inf
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _save_wandb_artifact(self, path: Path, alias: str) -> None:
        artifact = wandb.Artifact(
            name=Checkpointer.checkpoint_name(wandb.run.id, None), type="model"
        )
        artifact.add_file(str(path), name=path.name)
        wandb.run.log_artifact(artifact, aliases=[alias])

    def _on_step(self) -> bool:
        if self.n_calls % self.every_n_steps == 0:
            self.model.save(self.save_dir / "latest.zip")
        if self.eval_callback.best_mean_reward > self.best_mean_reward:
            self.best_mean_reward = self.eval_callback.best_mean_reward
            self.model.save(self.save_dir / "best.zip")
        return True

    def _on_training_end(self) -> None:
        self.model.save(self.save_dir / "latest.zip")
        if self.save_to_wandb and wandb.run is not None:
            for alias in ("best", "latest"):
                path: Path = self.save_dir / f"{alias}.zip"
                if path.exists():
                    self._save_wandb_artifact(path, alias=alias)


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
