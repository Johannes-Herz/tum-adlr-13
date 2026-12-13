from pathlib import Path
from typing import Any, Literal

import torch
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import configure_logger
from stable_baselines3.common.vec_env import VecEnv, VecMonitor
from torch.utils.data import ConcatDataset

from tactex.configs.data import DataConfig as BaseDataConfig
from tactex.data.datasets import build_dataset
from tactex.manager import ModuleManager
from tactex.reconstruction.manager import ModelManager
from tactex.rl.actions import ActionMapper
from tactex.rl.callbacks import SB3WandBVideoCallback
from tactex.rl.config import (
    ActionConfig,
    AlgorithmConfig,
    CustomPPOConfig,
    EnvConfig,
    ReconstructorConfig,
    RewardConfig,
    TrainConfig,
)
from tactex.rl.env import TactexEnv
from tactex.rl.observation import ObservationMapper
from tactex.rl.registry import (
    ACTION_MAPPERS,
    REWARD_FUNCTIONS,
    SB3_ALGORITHMS,
    SB3_FEATURE_EXTRACTORS,
)
from tactex.rl.rewards import RewardFunction
from tactex.rl.sb3 import TactexSB3Wrapper
from tactex.rl.trainer import PPOTrainer
from tactex.settings import VAL_SEED, get_settings
from tactex.training.manager import TrainManager as BaseTrainManager
from tactex.training.wandb import WandBRun


class ReconstructorManager(ModuleManager[ReconstructorConfig]):
    def build(
        self,
        config: ReconstructorConfig | None = None,
    ) -> tuple[torch.nn.Module, tuple[ModelManager]]:
        cfg: ReconstructorConfig = self._resolve_config(overrides=config)

        model_manager: ModelManager = ModelManager(config=cfg.model)
        model: torch.nn.Module = model_manager.build()
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        return model, (model_manager,)


class RewardManager(ModuleManager[RewardConfig]):
    def build(self, config: RewardConfig | None = None) -> RewardFunction:
        cfg: RewardConfig = self._resolve_config(overrides=config)
        cls = REWARD_FUNCTIONS.get(cfg.type)
        if cls is None:
            raise ValueError(f"Unknown reward type: {cfg.type}")
        return cls(**self.extract_kwargs(cls, cfg))


class ActionManager(ModuleManager[ActionConfig]):
    def build(
        self, resolution: int, config: ActionConfig | None = None
    ) -> ActionMapper:
        cfg: ActionConfig = self._resolve_config(overrides=config)
        cls = ACTION_MAPPERS.get(cfg.type)
        if cls is None:
            raise ValueError(f"Unknown action type: {cfg.type}")
        return cls(**self.extract_kwargs(cls, cfg), resolution=resolution)


class DataManager(ModuleManager[BaseDataConfig]):
    def build(
        self,
        split: Literal["train", "val", "test"],
        config: BaseDataConfig | None = None,
    ) -> ConcatDataset:
        cfg: BaseDataConfig = self._resolve_config(overrides=config)

        return build_dataset(config=cfg, split=split)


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
        config: EnvConfig | None = None,
    ) -> TactexEnv | TactexSB3Wrapper:
        cfg: EnvConfig = self._resolve_config(overrides=config)

        env: TactexEnv = TactexEnv(
            num_envs=cfg.num_envs,
            max_rays=cfg.max_rays,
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
        env: VecEnv,
        device: torch.device,
        seed: int,
        config: AlgorithmConfig | None = None,
    ) -> BaseAlgorithm | None:
        cfg: AlgorithmConfig = self._resolve_config(overrides=config)
        if isinstance(cfg, CustomPPOConfig):
            return None

        cls: type[BaseAlgorithm] = SB3_ALGORITHMS[cfg.type]
        if cfg.ckpt_path is not None:
            path: Path = (
                cfg.ckpt_path
                if cfg.ckpt_path.is_absolute()
                else get_settings().models_root / cfg.ckpt_path
            )
            if not path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            overrides: dict[str, Any] = self.extract_kwargs(cls, cfg, exclude={"type"})
            algorithm = cls.load(
                path,
                env=env,
                device=device,
                custom_objects=overrides | {"lr_schedule": lambda _: cfg.learning_rate},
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
                    cfg.features_extractor
                ],
                "features_extractor_kwargs": {"features_dim": cfg.features_dim},
            },
            tensorboard_log=str(get_settings().data_root / "tensorboard"),
            verbose=0,
            **self.extract_kwargs(cls, cfg, exclude={"type"}),
        )

    def _build_custom_ppo(
        self,
        env: TactexEnv | VecEnv,
        device: torch.device,
        seed: int | None = None,
    ) -> PPOTrainer:
        raise NotImplementedError(
            "Custom PPO is built by PPOTrainer, not by AlgorithmManager. Implement here if you want to build a custom PPO trainer using AlgorithmManager."
        )


class TrainManager(BaseTrainManager[TrainConfig]):
    SYNC_TENSORBOARD = True

    def _get_callbacks(
        self,
        cfg: TrainConfig,
        eval_env: TactexEnv | VecEnv,
        run_dir: Path,
        run: WandBRun | None,
    ) -> list:
        callbacks: list = []
        tactex_eval_env: TactexEnv = (
            eval_env if isinstance(eval_env, TactexEnv) else eval_env.venv.env
        )
        num_envs: int = cfg.env.num_envs
        eval_freq = max(cfg.ckpt_every // num_envs, 1)
        video_freq = max(cfg.video_every // num_envs, 1)
        if cfg.ckpt_every > 0 and cfg.is_sb3:
            callbacks.append(
                EvalCallback(
                    eval_env=eval_env,
                    best_model_save_path=run_dir,
                    n_eval_episodes=min(
                        len(tactex_eval_env.dataset), 128
                    ),  # Limit the number of evaluation episodes to avoid long evaluation times
                    log_path=run_dir,
                    eval_freq=eval_freq,
                    verbose=0,
                )
            )
        if cfg.is_sb3 and cfg.wandb is not None:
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
        BaseAlgorithm,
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

        algorithm: BaseAlgorithm | None = AlgorithmManager(config=cfg.algorithm).build(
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

    def _train(self, cfg: TrainConfig, run_dir: Path, run: WandBRun | None) -> None:
        (
            reconstructor,
            env,
            eval_env,
            algorithm,
        ) = self._build_modules(cfg=cfg)

        if isinstance(cfg.algorithm, CustomPPOConfig):
            # For custom PPO, we use our own PPOTrainer class instead of the SB3 PPO class.

            ppo_trainer = PPOTrainer(config=cfg, envs=env)
            run = run.run if run is not None else None

            # For now, use same logger as sb3
            logger = configure_logger(
                tensorboard_log=f"{get_settings().data_root / 'tensorboard'}",
                tb_log_name=cfg.name,
            )
            try:
                return ppo_trainer.train(wandb_run=run, logger=logger)
            finally:
                logger.close()

        callbacks: list = self._get_callbacks(
            cfg=cfg, eval_env=eval_env, run_dir=run_dir, run=run
        )
        reconstructor.to(cfg.device).eval()

        return algorithm.learn(
            total_timesteps=cfg.algorithm.total_timesteps,
            progress_bar=True,
            callback=callbacks,
        )
