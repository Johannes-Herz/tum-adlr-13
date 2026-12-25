from collections.abc import Callable
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

import wandb
from tactex.reconstruction.callbacks import Checkpointer
from tactex.rl.env import TactexEnv
from tactex.rl.trainer import PPOTrainer
from tactex.training.wandb import WandBRun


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


class PPOCallback:
    """Provide optional hooks for Custom PPO training."""

    def on_training_start(self, trainer: PPOTrainer) -> None:
        """Run before the first rollout, after any checkpoint is loaded.

        Args:
            trainer: Trainer with its initial or restored state.

        Returns:
            None.
        """

    def on_rollout_end(self, trainer: PPOTrainer, metrics: dict[str, float]) -> None:
        """Run after the rollout and its learning phase.

        Args:
            trainer: Trainer after the update.
            metrics: Current rollout metrics shared by the callbacks.

        Returns:
            None.
        """

    def on_training_end(self, trainer: PPOTrainer) -> None:
        """Run after training completes.

        Args:
            trainer: Trainer with its final state.

        Returns:
            None.
        """


class PPOEvalCallback(PPOCallback):
    """Add validation metrics to the rollout metrics at scheduled intervals."""

    def __init__(self, eval_env: TactexEnv, every_n_rollouts: int) -> None:
        """
        Args:
            eval_env: Evaluation environment.
            every_n_rollouts: Positive number of rollouts between validations.

        Returns:
            None.
        """
        self.eval_env = eval_env
        self.every_n_rollouts = every_n_rollouts

    def on_rollout_end(self, trainer: PPOTrainer, metrics: dict[str, float]) -> None:
        """Validate when the interval is due or the final rollout completes.

        Args:
            trainer: Trainer used to run validation.
            metrics: Rollout metrics to update in place.

        Returns:
            None.
        """
        rollout = trainer.completed_rollouts
        if (
            rollout % self.every_n_rollouts == 0
            or rollout == trainer.config.num_rollouts
        ):
            metrics.update(trainer.validation_phase(self.eval_env))


class PPOCheckpointer(PPOCallback):
    """Run after PPOEvalCallback to use the current rollout's validation IoU."""

    def __init__(
        self,
        save_dir: Path,
        every_n_steps: int,
        run: WandBRun | None,
        save_checkpoint: Callable[[PPOTrainer, Path], None],
    ) -> None:
        """
        Args:
            save_dir: Directory for checkpoint files.
            every_n_steps: Interval in environment transitions. Zero disables
                periodic saves.
            run: Optional W&B run for uploading checkpoint artifacts.
            save_checkpoint: Function that saves a trainer state to a path.

        Returns:
            None.
        """
        self.save_dir = save_dir
        self.every_n_steps = every_n_steps
        self.run = run
        self.save_checkpoint = save_checkpoint

    def on_training_start(self, trainer: PPOTrainer) -> None:
        """Start the checkpoint interval at the current transition count.

        Args:
            trainer: Trainer providing the initial or restored step counter.

        Returns:
            None.
        """
        self.last_checkpoint = trainer.agent.step * trainer.num_envs

    def on_rollout_end(self, trainer: PPOTrainer, metrics: dict[str, float]) -> None:
        """Save the best checkpoint (highest final validation IoU) and the latest when due.

        Args:
            trainer: Trainer whose state is saved.
            metrics: Rollout metrics with validation IoU when available.

        Returns:
            None.
        """
        score = metrics.get("val/final_iou_mean")
        if score is not None and score > trainer.best_iou:
            trainer.best_iou = score
            self.save_checkpoint(trainer, self.save_dir / "best.pt")

        steps = trainer.agent.step * trainer.num_envs
        if self.every_n_steps and steps - self.last_checkpoint >= self.every_n_steps:
            self.save_checkpoint(trainer, self.save_dir / "latest.pt")
            self.last_checkpoint = steps

    def on_training_end(self, trainer: PPOTrainer) -> None:
        """Save the final checkpoint and upload available artifacts to W&B.

        Args:
            trainer: Trainer whose final state is saved.

        Returns:
            None.
        """
        self.save_checkpoint(trainer, self.save_dir / "latest.pt")
        if self.run is None:
            return
        for alias in ("best", "latest"):
            path = self.save_dir / f"{alias}.pt"
            if path.exists():
                artifact = wandb.Artifact(f"ppo-actor-{self.run.run.id}", type="model")
                artifact.add_file(str(path))
                self.run.run.log_artifact(artifact, aliases=[alias])


class PPOWandBVideoCallback(PPOCallback):
    """Log evaluation videos to W&B at scheduled rollout boundaries."""

    def __init__(
        self,
        eval_env: TactexEnv,
        run: WandBRun,
        every_n_steps: int,
        log_video: Callable[[PPOTrainer, TactexEnv, WandBRun], None],
    ) -> None:
        """
        Args:
            eval_env: Evaluation environment.
            run: W&B run that receives the video.
            every_n_steps: Video interval in environment transitions.
            log_video: Function that logs a trainer's evaluation rollout.

        Returns:
            None.
        """
        self.run = run
        self.every_n_steps = every_n_steps
        self.log_video = log_video
        self.eval_env = eval_env

    def on_training_start(self, trainer: PPOTrainer) -> None:
        """Start the video interval at the current transition count.

        Args:
            trainer: Trainer providing the initial or restored step counter.

        Returns:
            None.
        """
        self.last_video = trainer.agent.step * trainer.num_envs

    def on_rollout_end(self, trainer: PPOTrainer, metrics: dict[str, float]) -> None:
        """Log an evaluation video when the transition interval is reached.

        Args:
            trainer: Trainer used to produce the evaluation rollout.
            metrics: Shared rollout metrics supplied by the hook interface.

        Returns:
            None.
        """
        steps = trainer.agent.step * trainer.num_envs
        if steps - self.last_video >= self.every_n_steps:
            self.log_video(trainer, self.eval_env, self.run)
            self.last_video = steps
