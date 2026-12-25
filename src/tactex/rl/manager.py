import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import numpy as np
import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.utils import configure_logger
from stable_baselines3.common.vec_env import VecEnv, VecMonitor
from torch.utils.data import ConcatDataset
from tqdm import tqdm

import wandb
from tactex.configs.data import DataConfig as BaseDataConfig
from tactex.data.datasets import build_dataset
from tactex.manager import ModuleManager
from tactex.reconstruction.manager import ModelManager
from tactex.rl.actions import ActionMapper
from tactex.rl.buffer import RolloutBuffer
from tactex.rl.callbacks import (
    PPOCallback,
    PPOCheckpointer,
    PPOEvalCallback,
    PPOWandBVideoCallback,
    SB3Checkpointer,
    SB3WandBVideoCallback,
)
from tactex.rl.config import (
    ActionConfig,
    AlgorithmConfig,
    CustomPPOConfig,
    EnvConfig,
    ReconstructorConfig,
    RewardConfig,
    TrainConfig,
    _RewardTermBase,
)
from tactex.rl.env import TactexEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork
from tactex.rl.observation import ObservationMapper
from tactex.rl.ppo import PPOAgent
from tactex.rl.registry import (
    ACTION_MAPPERS,
    REWARD_FUNCTIONS,
    SB3_ALGORITHMS,
    SB3_FEATURE_EXTRACTORS,
)
from tactex.rl.rewards import RewardFunction, WeightedSumRewardFunction
from tactex.rl.sb3 import TactexSB3Wrapper
from tactex.rl.trainer import PPOTrainer
from tactex.rl.training import create_optimizer
from tactex.settings import VAL_SEED, get_settings
from tactex.training.manager import TrainManager as BaseTrainManager
from tactex.training.wandb import WandBRun


class ReconstructorManager(ModuleManager[ReconstructorConfig]):
    def build(self) -> tuple[torch.nn.Module, tuple[ModelManager]]:
        model_manager: ModelManager = ModelManager(config=self.config.model)
        model: torch.nn.Module = model_manager.build()
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        return model, (model_manager,)


class RewardManager(ModuleManager[RewardConfig]):
    def build(self) -> RewardFunction:
        terms: list[tuple[RewardFunction, float]] = []
        for name, cls in REWARD_FUNCTIONS.items():
            term: _RewardTermBase = getattr(self.config, name)
            if term is not None:
                terms.append((cls(**self.extract_kwargs(cls, term)), term.weight))
        return WeightedSumRewardFunction(terms)


class ActionManager(ModuleManager[ActionConfig]):
    def build(self, resolution: int) -> ActionMapper:
        cls = ACTION_MAPPERS.get(self.config.type)
        if cls is None:
            raise ValueError(f"Unknown action type: {self.config.type}")
        return cls(**self.extract_kwargs(cls, self.config), resolution=resolution)


class DataManager(ModuleManager[BaseDataConfig]):
    def build(self, split: Literal["train", "val", "test"]) -> ConcatDataset:
        return build_dataset(config=self.config, split=split)


class EnvManager(ModuleManager[EnvConfig]):
    def build(
        self,
        dataset: ConcatDataset,
        reconstruction_model: torch.nn.Module,
        reward_function: RewardFunction,
        action_mapper: ActionMapper,
        observation_mapper: ObservationMapper,
        resolution: float,
        sb3: bool,
    ) -> TactexEnv | TactexSB3Wrapper:

        env: TactexEnv = TactexEnv(
            num_envs=self.config.num_envs,
            max_rays=self.config.max_rays,
            dataset=dataset,
            reconstruction_model=reconstruction_model,
            reward_function=reward_function,
            action_mapper=action_mapper,
            observation_mapper=observation_mapper,
            resolution=resolution,
        )
        if sb3:
            return VecMonitor(TactexSB3Wrapper(env))
        else:
            return env


class AlgorithmManager(ModuleManager[AlgorithmConfig]):
    def build(
        self,
        env: TactexEnv | VecEnv,
        device: torch.device,
        seed: int,
        eval_env: TactexEnv | VecEnv,
    ) -> BaseAlgorithm | PPOTrainer:
        if isinstance(self.config, CustomPPOConfig):
            return self._build_custom_ppo(env, eval_env, device, seed)

        cls: type[BaseAlgorithm] = SB3_ALGORITHMS[self.config.type]
        if self.config.ckpt_path is not None:
            path: Path = (
                self.config.ckpt_path
                if self.config.ckpt_path.is_absolute()
                else get_settings().models_root / self.config.ckpt_path
            )
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            overrides: dict[str, Any] = self.extract_kwargs(
                cls, self.config, exclude={"type"}
            )
            algorithm = cls.load(
                path,
                env=env,
                device=device,
                custom_objects=overrides
                | {"lr_schedule": lambda _: self.config.learning_rate},
            )
            algorithm.set_random_seed(seed)
            return algorithm

        return cls(
            policy="MultiInputPolicy",
            env=env,
            device=device,
            seed=seed,
            policy_kwargs={
                "features_extractor_class": SB3_FEATURE_EXTRACTORS[
                    self.config.features_extractor
                ],
                "features_extractor_kwargs": {"features_dim": self.config.features_dim},
            },
            verbose=0,
            **self.extract_kwargs(cls, self.config, exclude={"type"}),
        )

    def _build_custom_ppo(
        self,
        env: TactexEnv,
        eval_env: TactexEnv,
        device: torch.device,
        seed: int,
    ) -> PPOTrainer:
        cfg = self.config
        actor = ActorNetwork(
            env.single_observation_space,
            cfg.actor_observation_keys,
            radial_offset=cfg.radial_offset,
        ).to(device)
        critic = CriticNetwork(
            env.single_observation_space, cfg.critic_observation_keys
        ).to(device)
        optimizer, scheduler = create_optimizer(
            actor, critic, cfg.num_rollouts, cfg.learning_rate, cfg.end_lr
        )
        batch_size = env.num_envs * cfg.n_steps
        buffer = RolloutBuffer(
            num_envs=env.num_envs,
            batch_size=batch_size,
            minibatch_size=batch_size // cfg.num_minibatches,
            epochs_per_rollout=cfg.epochs_per_rollout,
            rng=torch.Generator(device=device).manual_seed(seed),
        )
        agent = PPOAgent(actor, critic, buffer, env, device=device)
        trainer = PPOTrainer(cfg, agent, optimizer, scheduler, eval_env)
        if cfg.ckpt_path is not None:
            path = cfg.ckpt_path
            if not path.is_absolute():
                path = get_settings().models_root / path
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            if checkpoint.get("radial_offset", False) != cfg.radial_offset:
                raise ValueError("Checkpoint and config disagree on radial_offset.")
            saved_config = checkpoint.get("algorithm_config")
            if saved_config is not None:
                for field in (
                    "actor_observation_keys",
                    "critic_observation_keys",
                    "radial_offset",
                ):
                    if saved_config[field] != getattr(cfg, field):
                        raise ValueError(f"Checkpoint and config disagree on {field}.")
            trainer.load_state_dict(checkpoint)
        return trainer


class TrainManager(BaseTrainManager[TrainConfig]):
    SYNC_TENSORBOARD = True

    def _get_callbacks(
        self,
        cfg: TrainConfig,
        eval_env: TactexEnv | VecEnv,
        run_dir: Path,
        run: WandBRun | None,
    ) -> list:
        """Select callbacks for the configured training backend.

        Args:
            cfg: Training configuration.
            eval_env: Evaluation environment.
            run_dir: Directory for run outputs.
            run: Optional active W&B run.

        Returns:
            List of configured SB3 or Custom PPO callbacks.
        """
        if cfg.is_sb3:
            return self._get_sb3_callbacks(cfg, eval_env, run_dir, run)
        return []

    def _get_custom_callbacks(
        self,
        cfg: TrainConfig,
        run_dir: Path,
        run: WandBRun | None,
    ) -> list[PPOCallback]:
        """Build the Custom PPO callbacks in execution order.

        Args:
            cfg: Training configuration.
            run_dir: Directory for checkpoint files.
            run: Optional W&B run for videos and checkpoint artifacts.

        Returns:
            A list containing the evaluation (if enabled), checkpointer, and
            W&B video (if a W&B run is active) callbacks.
        """
        callbacks: list[PPOCallback] = []
        if cfg.algorithm.val_every:
            callbacks.append(PPOEvalCallback(cfg.algorithm.val_every))
        callbacks.append(
            PPOCheckpointer(
                save_dir=run_dir,
                every_n_steps=cfg.ckpt_every,
                run=run,
                save_checkpoint=self._save_custom_checkpoint,
            )
        )
        if run is not None:
            callbacks.append(
                PPOWandBVideoCallback(
                    run=run,
                    every_n_steps=cfg.video_every,
                    log_video=self._log_custom_video,
                )
            )
        return callbacks

    def _get_sb3_callbacks(
        self,
        cfg: TrainConfig,
        eval_env: TactexEnv | VecEnv,
        run_dir: Path,
        run: WandBRun | None,
    ) -> list[BaseCallback]:
        callbacks: list[BaseCallback] = []
        tactex_eval_env: TactexEnv = (
            eval_env if isinstance(eval_env, TactexEnv) else eval_env.venv.env
        )
        num_envs: int = cfg.env.num_envs
        eval_freq = max(cfg.ckpt_every // num_envs, 1)
        video_freq = max(cfg.video_every // num_envs, 1)
        if cfg.ckpt_every > 0:
            eval_callback: EvalCallback = EvalCallback(
                eval_env=eval_env,
                n_eval_episodes=min(
                    len(tactex_eval_env.dataset), 128
                ),  # Limit the number of evaluation episodes to avoid long evaluation times
                log_path=run_dir,
                eval_freq=eval_freq,
                verbose=0,
            )
            callbacks.append(eval_callback)
            callbacks.append(
                SB3Checkpointer(
                    eval_callback=eval_callback,
                    save_dir=run_dir,
                    every_n_steps=eval_freq,
                    save_to_wandb=run is not None,
                )
            )
        if cfg.wandb is not None:
            callbacks.append(
                SB3WandBVideoCallback(
                    eval_env=tactex_eval_env,
                    every_n_steps=video_freq,
                    deterministic=True,
                )
            )
        return callbacks

    def _build_modules(
        self, cfg: TrainConfig
    ) -> tuple[
        torch.nn.Module,
        TactexEnv | VecEnv,
        TactexEnv | VecEnv,
        BaseAlgorithm | PPOTrainer,
    ]:
        resolution: int = cfg.data.resolution

        reward_function: RewardFunction = RewardManager(config=cfg.reward).build()
        observation_mapper: ObservationMapper = ObservationMapper(resolution)
        action_mapper: ActionMapper = ActionManager(config=cfg.action).build(
            resolution=resolution
        )
        reconstructor, _ = ReconstructorManager(config=cfg.reconstructor).build()
        reconstructor.to(cfg.device).eval()

        data_manager: DataManager = DataManager(config=cfg.data)
        train_dataset: ConcatDataset = data_manager.build(
            split="train",
        )
        val_dataset: ConcatDataset = data_manager.build(
            split="val",
        )
        env: TactexEnv | VecEnv = EnvManager(config=cfg.env).build(
            dataset=train_dataset,
            reconstruction_model=reconstructor,
            reward_function=reward_function,
            action_mapper=action_mapper,
            observation_mapper=observation_mapper,
            resolution=resolution,
            sb3=cfg.is_sb3,
        )
        if isinstance(env, VecEnv):
            env.seed(cfg.seed)
        else:
            env.reset(seed=cfg.seed)

        eval_env: TactexEnv | VecEnv = EnvManager(config=cfg.env).build(
            dataset=val_dataset,
            reconstruction_model=reconstructor,
            reward_function=reward_function,
            action_mapper=action_mapper,
            observation_mapper=observation_mapper,
            resolution=resolution,
            sb3=cfg.is_sb3,
        )

        if isinstance(eval_env, VecEnv):
            eval_env.seed(VAL_SEED)
        else:
            eval_env.reset(seed=VAL_SEED)

        algorithm: BaseAlgorithm | PPOTrainer = AlgorithmManager(
            config=cfg.algorithm
        ).build(
            env=env,
            device=cfg.device,
            seed=cfg.seed,
            eval_env=eval_env,
        )

        return (
            reconstructor,
            env,
            eval_env,
            algorithm,
        )

    def _train(
        self, cfg: TrainConfig, run_dir: Path, run: WandBRun | None
    ) -> BaseAlgorithm | PPOTrainer:
        (
            reconstructor,
            _env,
            eval_env,
            algorithm,
        ) = self._build_modules(cfg=cfg)

        callbacks = self._get_callbacks(
            cfg=cfg, eval_env=eval_env, run_dir=run_dir, run=run
        )
        if isinstance(algorithm, PPOTrainer):
            return self._train_custom(cfg, algorithm, run_dir, run)

        reconstructor.to(cfg.device).eval()

        algorithm.tensorboard_log = str(run_dir / "tensorboard")
        algorithm.learn(
            total_timesteps=cfg.algorithm.total_timesteps,
            progress_bar=True,
            callback=callbacks,
        )
        return algorithm

    @staticmethod
    def _save_custom_checkpoint(trainer: PPOTrainer, path: Path) -> None:
        """Save the custom PPO training state to a checkpoint atomically. Use a temporary
        file to avoid leaving a corrupted checkpoint if the process is interrupted.

        Args:
            trainer: Trainer whose state is saved.
            path: Destination checkpoint path.

        Returns:
            None.
        """
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            torch.save(trainer.state_dict(), temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def _train_custom(
        self, cfg: TrainConfig, trainer: PPOTrainer, run_dir: Path, run: WandBRun | None
    ) -> PPOTrainer:
        logger = configure_logger(
            tensorboard_log=str(run_dir / "tensorboard"), tb_log_name="custom_ppo"
        )
        start_time = time.perf_counter()
        start_step = trainer.agent.step * trainer.num_envs
        last_checkpoint = start_step
        last_video = start_step
        try:
            for _ in tqdm(
                range(trainer.completed_rollouts, cfg.algorithm.num_rollouts),
                desc="PPO training",
                unit="rollout",
            ):
                metrics = trainer.train_rollout()
                steps = trainer.agent.step * trainer.num_envs
                rollout = trainer.completed_rollouts
                if cfg.algorithm.val_every and (
                    rollout % cfg.algorithm.val_every == 0
                    or rollout == cfg.algorithm.num_rollouts
                ):
                    metrics.update(trainer.validation_phase())
                    score = metrics["val/final_iou_mean"]
                    if score > trainer.best_iou:
                        trainer.best_iou = score
                        self._save_custom_checkpoint(trainer, run_dir / "best.pt")
                metrics["time/fps"] = (steps - start_step) / (
                    time.perf_counter() - start_time
                )
                for name, value in metrics.items():
                    logger.record(name, value)
                logger.dump(step=steps)
                if cfg.ckpt_every and steps - last_checkpoint >= cfg.ckpt_every:
                    self._save_custom_checkpoint(trainer, run_dir / "latest.pt")
                    last_checkpoint = steps
                if run is not None and steps - last_video >= cfg.video_every:
                    self._log_custom_video(trainer, run)
                    last_video = steps
            self._save_custom_checkpoint(trainer, run_dir / "latest.pt")
            if run is not None:
                for alias in ("best", "latest"):
                    path = run_dir / f"{alias}.pt"
                    if path.exists():
                        artifact = wandb.Artifact(
                            f"ppo-actor-{run.run.id}", type="model"
                        )
                        artifact.add_file(str(path))
                        run.run.log_artifact(artifact, aliases=[alias])
            return trainer
        finally:
            logger.close()

    @staticmethod
    @torch.inference_mode()
    def _log_custom_video(trainer: PPOTrainer, run: WandBRun) -> None:
        """Render an evaluation video using deterministic policy actions
        and log it to W&B.

        Args:
            trainer: Trainer providing the actor and evaluation environment.
            run: W&B run that receives the video.

        Returns:
            None.
        """
        env = trainer.eval_env
        was_training = trainer.actor.training
        trainer.actor.eval()
        frames = []
        try:
            obs, _ = env.reset(indices=np.zeros(env.num_envs, dtype=int))
            for _ in range(env.max_rays):
                inputs = trainer.actor.prepare(obs, trainer.device)
                angles = (
                    trainer.actor.predict_angles(inputs, deterministic=True)
                    .cpu()
                    .numpy()
                )
                obs, *_ = env.step(env.action_mapper.from_angles(angles))
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
        finally:
            trainer.actor.train(was_training)
        if frames:
            video = np.transpose(np.stack(frames), (0, 3, 1, 2))
            run.run.log({"eval/rollout": wandb.Video(video, fps=4, format="gif")})
