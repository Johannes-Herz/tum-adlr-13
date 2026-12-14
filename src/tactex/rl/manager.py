import inspect
import random
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import configure_logger
from stable_baselines3.common.vec_env import VecEnv, VecMonitor

from tactex.configs.file import FileConfig
from tactex.data.split import load_dataset_splits
from tactex.manager import ModuleManager
from tactex.reconstruction.callbacks import WandBRun
from tactex.reconstruction.data import OccupancyGridDataset
from tactex.reconstruction.manager import ModelManager
from tactex.rl.actions import (
    AbsoluteAngleActionMapper,
    ActionMapper,
    DirectionVectorActionMapper,
    RelativeAngleActionMapper,
)
from tactex.rl.callbacks import SB3WandBVideoCallback
from tactex.rl.cnn import CNN
from tactex.rl.config import (
    ActionConfig,
    AlgorithmConfig,
    DatasetConfig,
    EnvConfig,
    PolicyConfig,
    ReconstructorConfig,
    RewardConfig,
    TrainConfig,
)
from tactex.rl.env import TactexEnv
from tactex.rl.observation import ObservationMapper
from tactex.rl.policy import (
    ModelPolicy,
    RandomPolicy,
    RandomRadialPolicy,
    TactexPolicy,
    UniformRadialPolicy,
    VanDerCorputRadialPolicy,
)
from tactex.rl.rewards import (
    IoUReward,
    MSEReward,
    NearContactPenalty,
    RepeatRayPenalty,
    RewardFunction,
)
from tactex.rl.sb3 import TactexSB3Wrapper
from tactex.rl.trainer import PPOTrainer
from tactex.settings import VAL_SEED, get_settings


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


class PolicyManager(ModuleManager[PolicyConfig]):
    MODELS: ClassVar[dict[str, type[torch.nn.Module]]] = {
        "cnn": CNN,
    }

    def build(
        self,
        action_mapper: ActionMapper,
        max_steps: int | None = None,
        config: PolicyConfig | None = None,
    ) -> TactexPolicy | None:
        cfg: PolicyConfig = self._resolve_config(overrides=config)

        if cfg.type == "random":
            return RandomPolicy(action_mapper=action_mapper)
        if cfg.type == "radial.random":
            return RandomRadialPolicy(action_mapper=action_mapper, max_steps=max_steps)
        if cfg.type == "radial.uniform":
            return UniformRadialPolicy(action_mapper=action_mapper, max_steps=max_steps)
        if cfg.type == "radial.vandercorput":
            return VanDerCorputRadialPolicy(
                action_mapper=action_mapper, max_steps=max_steps
            )
        if cfg.type == "sb3":
            return None
        if cfg.type == "model":
            if cfg.model is None:
                raise ValueError(
                    "Model configuration must be provided for 'model' policy."
                )
            model_cls: type[torch.nn.Module] = self.MODELS.get(cfg.model.type)
            if model_cls is None:
                raise ValueError(f"Unknown model type: {cfg.model.type}")

            kwargs: dict[str, Any] = self._extract_kwargs(model_cls, cfg.model)
            params: dict[str, inspect.Parameter] = inspect.signature(
                model_cls
            ).parameters
            if "action_dim" in params and "action_dim" not in kwargs:
                kwargs["action_dim"] = action_mapper.dim

            model: torch.nn.Module = model_cls(**kwargs)
            return ModelPolicy(action_mapper=action_mapper, model=model)

        raise ValueError(f"Unknown policy type: {cfg.type}")

    @staticmethod
    def _extract_kwargs(
        fn: Callable, cfg: FileConfig, exclude: set[str] | None = None
    ) -> dict[str, Any]:
        exclude = exclude or set()
        params = inspect.signature(fn.__init__).parameters
        return {
            k: v
            for k, v in cfg.model_dump().items()
            if k in params and k not in exclude
        }

    def build_sb3_policy_kwargs(
        self, config: PolicyConfig | None = None
    ) -> dict[str, Any] | None:
        cfg: PolicyConfig = self._resolve_config(overrides=config)
        if cfg.type != "sb3" or cfg.model is None:
            return None
        return {
            "features_extractor_class": self.MODELS[cfg.model.type],
            "features_extractor_kwargs": self._extract_kwargs(
                self.MODELS[cfg.model.type], cfg.model
            ),
        }


class RewardManager(ModuleManager[RewardConfig]):
    def build(self, config: RewardConfig | None = None) -> RewardFunction:
        cfg: RewardConfig = self._resolve_config(overrides=config)

        if cfg.type == "iou":
            reward = IoUReward(
                soft=cfg.soft,
                threshold=cfg.threshold,
                empty_ray_penalty=cfg.empty_ray_penalty,
                eps=cfg.eps,
            )
        elif cfg.type == "mse":
            reward = MSEReward(empty_ray_penalty=cfg.empty_ray_penalty)
        else:
            raise ValueError(f"Unknown reward type: {cfg.type}")

        if cfg.repeat_ray_penalty:
            reward = RepeatRayPenalty(
                base=reward,
                penalty=cfg.repeat_ray_penalty,
                tolerance_deg=cfg.repeat_ray_tolerance_deg,
            )
        if cfg.near_contact_penalty:
            reward = NearContactPenalty(
                base=reward,
                penalty=cfg.near_contact_penalty,
                threshold=cfg.near_contact_threshold,
            )
        return reward


class ActionManager(ModuleManager[ActionConfig]):
    def build(
        self, resolution: int, config: ActionConfig | None = None
    ) -> ActionMapper:
        cfg: ActionConfig = self._resolve_config(overrides=config)

        if cfg.type == "absolute.angle":
            return AbsoluteAngleActionMapper(resolution=resolution)
        if cfg.type == "relative.angle":
            return RelativeAngleActionMapper(resolution=resolution)
        if cfg.type == "direction.vector":
            return DirectionVectorActionMapper(resolution=resolution)

        raise ValueError(f"Unknown action type: {cfg.type}")


class DatasetManager(ModuleManager[DatasetConfig]):
    def build(
        self,
        split: Literal["train", "val", "test"],
        config: DatasetConfig | None = None,
        model_path: Path | None = None,
    ) -> OccupancyGridDataset:
        cfg: DatasetConfig = self._resolve_config(overrides=config)

        category_name = cfg.name if isinstance(cfg.name, str) else "_".join(cfg.name)

        if cfg.from_single_file:
            return self._build_from_single_file(split, cfg, model_path=model_path)

        limit: int | None = cfg.limits.get(split, None)
        dataset_dir: Path = (
            get_settings().data_root
            / "datasets"
            / category_name
            / f"res{cfg.resolution:03d}"
            / f"v{cfg.version:03d}"
        )
        return OccupancyGridDataset(
            root=dataset_dir,
            split=split,
            in_memory=cfg.in_memory,
            limit=limit,
        )

    def _build_from_single_file(
        self,
        split: Literal["train", "val", "test"],
        cfg: DatasetConfig,
        model_path: Path | None = None,
    ) -> OccupancyGridDataset:
        """Load a dataset from a single .npy file with corresponding split indices saved in a .npz
        file relative to the reconstruction model path."""

        train, val, test = load_dataset_splits(
            cfg.model_dump(), model_path=model_path, split_types=[split]
        )

        if split == "train":
            return train
        elif split == "val":
            return val
        elif split == "test":
            return test
        else:
            raise ValueError(
                f"Unknown split type: {split}. Expected 'train', 'val', or 'test'."
            )


class EnvManager(ModuleManager[EnvConfig]):
    def build(
        self,
        dataset: OccupancyGridDataset,
        reconstruction_model: torch.nn.Module,
        reward_function: RewardFunction,
        action_mapper: ActionMapper,
        observation_mapper: ObservationMapper,
        resolution: float,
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
        if cfg.sb3:
            return VecMonitor(TactexSB3Wrapper(env))
        else:
            return env


class AlgorithmManager(ModuleManager[AlgorithmConfig]):
    def build(
        self,
        env: TactexEnv | VecEnv,
        policy_kwargs: dict[str, Any] | None = None,
        device: torch.device | None = None,
        seed: int | None = None,
        config: AlgorithmConfig | None = None,
    ) -> BaseAlgorithm:
        cfg: AlgorithmConfig = self._resolve_config(overrides=config)

        algorithm: BaseAlgorithm = None
        if cfg.sb3:
            ckpt_path: Path | None = (
                None
                if cfg.checkpoint_path is None
                else (
                    cfg.checkpoint_path
                    if cfg.checkpoint_path.is_absolute()
                    else get_settings().models_root / cfg.checkpoint_path
                )
            )
            if ckpt_path is not None:
                if not ckpt_path.exists():
                    raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
                custom_objects: dict[str, Any] = {
                    "learning_rate": cfg.learning_rate,
                    "lr_schedule": lambda _: cfg.learning_rate,
                    "n_steps": cfg.n_steps,
                    "batch_size": cfg.batch_size,
                    "ent_coef": cfg.ent_coef,
                }
                if cfg.type == "ppo":
                    algorithm = PPO.load(
                        ckpt_path, env=env, device=device, custom_objects=custom_objects
                    )
                elif cfg.type == "sac":
                    algorithm = SAC.load(
                        ckpt_path, env=env, device=device, custom_objects=custom_objects
                    )
                algorithm.set_random_seed(seed)
            else:
                if cfg.type == "ppo":
                    algorithm = PPO(
                        policy="MultiInputPolicy",
                        env=env,
                        device=device,
                        seed=seed,
                        batch_size=cfg.batch_size,
                        n_steps=cfg.n_steps,
                        learning_rate=cfg.learning_rate,
                        ent_coef=cfg.ent_coef,
                        policy_kwargs=policy_kwargs,
                        tensorboard_log=f"{get_settings().data_root / 'tensorboard'!s}",
                        verbose=0,
                    )
                if cfg.type == "sac":
                    algorithm = SAC(
                        policy="MultiInputPolicy",
                        env=env,
                        device=device,
                        seed=seed,
                        buffer_size=cfg.buffer_size,
                        batch_size=cfg.batch_size,
                        learning_starts=cfg.learning_starts,
                        learning_rate=cfg.learning_rate,
                        ent_coef=cfg.ent_coef,
                        policy_kwargs=policy_kwargs,
                        tensorboard_log=f"{get_settings().data_root / 'tensorboard'!s}",
                        verbose=0,
                    )
        else:
            # Non-SB3 algorithms can be implemented here if needed
            pass
        if algorithm is None:
            raise ValueError(f"Unknown algorithm type: {cfg.type}")

        return algorithm


class TrainManager:
    def __init__(self, config: TrainConfig):
        self.config: TrainConfig = config
        self.reward_manager: RewardManager = RewardManager(config=self.config.reward)
        self.policy_manager: PolicyManager = PolicyManager(config=self.config.policy)
        self.action_manager: ActionManager = ActionManager(config=self.config.action)
        self.env_manager: EnvManager = EnvManager(config=self.config.env)
        self.reconstructor_manager: ReconstructorManager = ReconstructorManager(
            config=self.config.reconstructor
        )
        self.algorithm_manager: AlgorithmManager = AlgorithmManager(
            config=self.config.algorithm
        )
        self.dataset_manager: DatasetManager = DatasetManager(
            config=self.config.dataset
        )

    def _build_observation_mapper(
        self, resolution: int | None = None
    ) -> ObservationMapper:
        return ObservationMapper(resolution or self.config.dataset.resolution)

    def _get_callbacks(
        self, eval_env: TactexEnv | VecEnv, run_id: str | None = None
    ) -> list:
        callbacks: list = []
        raw_eval_env: TactexEnv = (
            eval_env if isinstance(eval_env, TactexEnv) else eval_env.venv.env
        )
        num_envs: int = self.config.env.num_envs
        eval_freq = max(self.config.ckpt_every // num_envs, 1)
        video_freq = max(self.config.video_every // num_envs, 1)
        if self.config.ckpt_every > 0:
            base_dir: Path = self.config.ckpt_path or (get_settings().models_root)
            checkpointer_save_dir: Path = (
                base_dir
                / "rl"
                / self.config.dataset.name
                / (run_id or self.config.name)
            )
            checkpointer_save_dir.mkdir(parents=True, exist_ok=True)
            if self.config.algorithm.sb3:
                callbacks.append(
                    EvalCallback(
                        eval_env=eval_env,
                        best_model_save_path=checkpointer_save_dir,
                        n_eval_episodes=min(
                            len(raw_eval_env.dataset), 128
                        ),  # Limit the number of evaluation episodes to avoid long evaluation times
                        log_path=checkpointer_save_dir,
                        eval_freq=eval_freq,
                        verbose=0,
                    )
                )
        if self.config.algorithm.sb3 and self.config.wandb is not None:
            callbacks.append(
                SB3WandBVideoCallback(
                    eval_env=raw_eval_env,
                    every_n_steps=video_freq,
                    deterministic=True,
                )
            )
        return callbacks

    def _build_modules(
        self, config: TrainConfig | None = None
    ) -> tuple[
        RewardFunction,
        ObservationMapper,
        ActionMapper,
        torch.nn.Module,
        OccupancyGridDataset,
        OccupancyGridDataset,
        TactexEnv | VecEnv,
        TactexEnv | VecEnv,
        TactexPolicy | None,
        BaseAlgorithm,
    ]:
        cfg: TrainConfig = config or self.config

        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

        reward: RewardFunction = self.reward_manager.build(config=cfg.reward)
        observation_mapper: ObservationMapper = self._build_observation_mapper(
            resolution=cfg.dataset.resolution
        )
        action_mapper: ActionMapper = self.action_manager.build(
            resolution=cfg.dataset.resolution, config=cfg.action
        )
        reconstructor, _ = self.reconstructor_manager.build(config=cfg.reconstructor)
        reconstructor.to(cfg.device).eval()
        train_dataset: OccupancyGridDataset = self.dataset_manager.build(
            split="train",
            config=cfg.dataset,
            model_path=cfg.reconstructor.model.checkpoint_path,
        )
        val_dataset = self.dataset_manager.build(
            split="val",
            config=cfg.dataset,
            model_path=cfg.reconstructor.model.checkpoint_path,
        )
        env: TactexEnv | VecEnv = self.env_manager.build(
            dataset=train_dataset,
            reconstruction_model=reconstructor,
            reward_function=reward,
            action_mapper=action_mapper,
            observation_mapper=observation_mapper,
            resolution=cfg.dataset.resolution,
            config=cfg.env,
        )

        eval_env: TactexEnv | VecEnv = self.env_manager.build(
            dataset=val_dataset,
            reconstruction_model=reconstructor,
            reward_function=reward,
            action_mapper=action_mapper,
            observation_mapper=observation_mapper,
            resolution=cfg.dataset.resolution,
            config=cfg.env,
        )

        # Return early for custom PPO, SB3 policy and algorithm not implemented for custom PPO
        if cfg.ppo is not None and cfg.ppo.custom:
            return (
                reward,
                observation_mapper,
                action_mapper,
                reconstructor,
                train_dataset,
                val_dataset,
                env,
                eval_env,
                None,  # policy
                None,  # algorithm
            )

        if isinstance(eval_env, VecEnv):
            eval_env.seed(VAL_SEED)
        else:
            eval_env.reset(seed=VAL_SEED)

        policy: TactexPolicy | None = self.policy_manager.build(
            action_mapper=action_mapper,
            max_steps=cfg.env.max_rays,
            config=cfg.policy,
        )
        sb3_policy_kwargs: dict[str, Any] | None = (
            self.policy_manager.build_sb3_policy_kwargs(config=cfg.policy)
        )
        algorithm = self.algorithm_manager.build(
            env=env,
            policy_kwargs=sb3_policy_kwargs,
            device=cfg.device,
            seed=cfg.seed,
            config=cfg.algorithm,
        )

        return (
            reward,
            observation_mapper,
            action_mapper,
            reconstructor,
            train_dataset,
            val_dataset,
            env,
            eval_env,
            policy,
            algorithm,
        )

    def _with_wandb(self) -> WandBRun:
        wandb_run_name: str = self.config.wandb.run_name or self.config.name
        return WandBRun(
            project=self.config.wandb.project,
            entity=self.config.wandb.entity,
            id=self.config.wandb.run_id,
            name=wandb_run_name,
            config=self.config.model_dump(mode="json"),
            sync_tensorboard=True,
        )

    def train(self) -> BaseAlgorithm:
        ctx: Any = (
            nullcontext(None) if self.config.wandb is None else self._with_wandb()
        )
        with ctx as wandb_run:
            (
                reward,
                observation_mapper,
                action_mapper,
                reconstructor,
                train_dataset,
                val_dataset,
                env,
                eval_env,
                policy,
                algorithm,
            ) = self._build_modules()

            if self.config.ppo is not None and self.config.ppo.custom:
                ppo_trainer = PPOTrainer(
                    config=self.config, envs=env, eval_env=eval_env
                )
                run = wandb_run.run if wandb_run is not None else None

                # For now, use same logger as sb3
                logger = configure_logger(
                    tensorboard_log=f"{get_settings().data_root / 'tensorboard'}",
                    tb_log_name=self.config.name,
                )
                try:
                    return ppo_trainer.train(wandb_run=run, logger=logger)
                finally:
                    logger.close()

            # TODO: We have to set everything to the correct device, but this is not yet implemented. For now, we just use the default device.

            callbacks: list = self._get_callbacks(
                eval_env=eval_env,
                run_id=wandb_run.run.id if wandb_run else None,
            )

            reconstructor.to(self.config.device).eval()

            if (
                self.config.policy.model is not None
                and self.config.policy.type == "model"
            ):
                pass  # policy.model.to(self.config.device) # Only for custom training functions!

            if self.config.algorithm.sb3:
                return algorithm.learn(
                    total_timesteps=self.config.total_timesteps,
                    progress_bar=True,
                    callback=callbacks,
                )
