import time
from pathlib import Path
from typing import Any, Literal

import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.utils import configure_logger
from stable_baselines3.common.vec_env import VecEnv, VecMonitor
from torch.utils.data import ConcatDataset
from tqdm import tqdm

from tactex.configs.data import DataConfig as BaseDataConfig
from tactex.data.datasets import build_dataset
from tactex.manager import ModuleManager
from tactex.reconstruction.manager import ModelManager
from tactex.rl.actions import ActionMapper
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
from tactex.rl.custom_ppo.buffer import RolloutBuffer
from tactex.rl.custom_ppo.networks import ActorNetwork, CriticNetwork
from tactex.rl.custom_ppo.ppo import PPOAgent
from tactex.rl.custom_ppo.trainer import PPOTrainer
from tactex.rl.custom_ppo.training import create_optimizer
from tactex.rl.env import TactexEnv
from tactex.rl.metrics import PPOMetric
from tactex.rl.observation import ObservationMapper
from tactex.rl.registry import (
    ACTION_MAPPERS,
    REWARD_FUNCTIONS,
    SB3_ALGORITHMS,
    SB3_FEATURE_EXTRACTORS,
)
from tactex.rl.rewards import RewardFunction, WeightedSumRewardFunction
from tactex.rl.sb3 import TactexSB3Wrapper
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
    ) -> BaseAlgorithm | PPOTrainer:
        if isinstance(self.config, CustomPPOConfig):
            return self._build_custom_ppo(env, device, seed)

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
        device: torch.device,
        seed: int,
    ) -> PPOTrainer:
        cfg = self.config
        actor = ActorNetwork(
            env.single_observation_space,
            cfg.actor_observation_keys,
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
        trainer = PPOTrainer(cfg, agent, optimizer, scheduler)
        if cfg.ckpt_path is not None:
            path = cfg.ckpt_path
            if not path.is_absolute():
                path = get_settings().models_root / path
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            sample_space = checkpoint["sample_space"]
            expected_sample_space = env.action_mapper.sample_space
            if sample_space != expected_sample_space:
                raise ValueError(
                    f"Checkpoint uses {sample_space!r}, but the configured action mapper "
                    f"expects {expected_sample_space!r}."
                )
            saved_config = checkpoint.get("algorithm_config")
            if saved_config is not None:
                for field in (
                    "actor_observation_keys",
                    "critic_observation_keys",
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
        return self._get_custom_callbacks(cfg, eval_env, run_dir, run)

    def _get_custom_callbacks(
        self,
        cfg: TrainConfig,
        eval_env: TactexEnv,
        run_dir: Path,
        run: WandBRun | None,
    ) -> list[PPOCallback]:
        """Build the Custom PPO callbacks in execution order.

        Args:
            cfg: Training configuration.
            eval_env: Evaluation environment.
            run_dir: Directory for checkpoint files.
            run: Optional W&B run for videos and checkpoint artifacts.

        Returns:
            A list containing the evaluation (if enabled), checkpointer, and
            W&B video (if a W&B run is active) callbacks.
        """
        callbacks: list[PPOCallback] = []
        if cfg.algorithm.val_every:
            callbacks.append(PPOEvalCallback(eval_env, cfg.algorithm.val_every))
        callbacks.append(
            PPOCheckpointer(
                save_dir=run_dir,
                every_n_steps=cfg.ckpt_every,
                run=run,
            )
        )
        if run is not None:
            callbacks.append(
                PPOWandBVideoCallback(
                    eval_env=eval_env,
                    run=run,
                    every_n_steps=cfg.video_every,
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
            return self._train_custom(cfg, algorithm, run_dir, callbacks)

        reconstructor.to(cfg.device).eval()

        algorithm.tensorboard_log = str(run_dir / "tensorboard")
        algorithm.learn(
            total_timesteps=cfg.algorithm.total_timesteps,
            progress_bar=True,
            callback=callbacks,
        )
        return algorithm

    def _train_custom(
        self,
        cfg: TrainConfig,
        trainer: PPOTrainer,
        run_dir: Path,
        callbacks: list[PPOCallback],
    ) -> PPOTrainer:
        logger = configure_logger(
            tensorboard_log=str(run_dir / "tensorboard"), tb_log_name="custom_ppo"
        )
        start_time = time.perf_counter()
        start_step = trainer.agent.step * trainer.num_envs
        try:
            # Callbacks are created in order of execution.
            for callback in callbacks:
                callback.on_training_start(trainer)

            for _ in tqdm(
                range(trainer.completed_rollouts, cfg.algorithm.num_rollouts),
                desc="PPO training",
                unit="rollout",
            ):
                metrics = trainer.train_rollout()
                steps = trainer.agent.step * trainer.num_envs
                for callback in callbacks:
                    callback.on_rollout_end(trainer, metrics)
                metrics[PPOMetric.ENV_STEPS_PER_SECOND] = (steps - start_step) / (
                    time.perf_counter() - start_time
                )
                for name, value in metrics.items():
                    logger.record(name, value)
                logger.dump(step=steps)

            for callback in callbacks:
                callback.on_training_end(trainer)
            return trainer
        finally:
            logger.close()
