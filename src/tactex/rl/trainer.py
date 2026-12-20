import re
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from stable_baselines3.common.logger import Logger
from torch import Tensor, nn
from tqdm import tqdm

import wandb
from tactex.paths import category_dir, res_dir, versioned_dir
from tactex.reconstruction.losses import BCEDiceLoss
from tactex.reconstruction.metrics import build_metrics
from tactex.reconstruction.unet import UNet
from tactex.rl.buffer import RolloutBuffer, RolloutMinibatch
from tactex.rl.config import TrainConfig
from tactex.rl.env import TactexEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork
from tactex.rl.ppo import PPOAgent
from tactex.rl.ppo_objectives import (
    calc_clipped_surrogated_objective,
    calc_value_func_loss,
    calc_von_mises_entropy,
)
from tactex.rl.training import create_optimizer
from tactex.rl.utils import grid_iou
from tactex.settings import VAL_SEED, get_settings


def _load_grid_split(
    grids_path: Path, split_path: Path, split: str
) -> tuple[np.ndarray, np.ndarray]:
    grids = np.load(grids_path, mmap_mode="r")
    if grids.ndim != 3 or grids.shape[1] != grids.shape[2]:
        raise ValueError(f"{grids_path} must contain grids of shape (N, R, R).")
    with np.load(split_path, allow_pickle=False) as splits:
        indices = splits[split]
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or np.any((indices < 0) | (indices >= len(grids)))
    ):
        raise ValueError(f"{split_path} does not contain valid {split} grid indices.")
    return grids, indices


def iter_grid_split(
    unet_path: Path,
    dataset_config: dict | None,
    grids_override: Path | None,
    *,
    split: str,
) -> Iterator[tuple[str, Path, np.ndarray, np.ndarray]]:
    """Yield the original grids and selected split indices for each category."""
    run_dir = unet_path.parent
    if run_dir.name.startswith("checkpoints_"):
        run_dir = run_dir.parent
    elif run_dir.parent.name == "sweep":
        run_dir = run_dir.parent.parent

    if dataset_config is None:
        # Older sweep checkpoints have no saved dataset config. Their run
        # directory still encodes the dataset, just like a regular run.
        version_dir = (
            run_dir if re.fullmatch(r"v\d{3}", run_dir.name) else run_dir.parent
        )
        if not re.fullmatch(
            r"res\d{3,}/v\d{3}", f"{version_dir.parent.name}/{version_dir.name}"
        ):
            if grids_override is not None:
                paths = list((run_dir / "splits").glob("*/split_indices.npz"))
                if len(paths) != 1:
                    raise ValueError(
                        f"Expected exactly one category in {run_dir / 'splits'}."
                    )
                grids, indices = _load_grid_split(grids_override, paths[0], split)
                yield paths[0].parent.name, grids_override, grids, indices
                return
            raise ValueError(f"Cannot infer the dataset from {unet_path}.")
        dataset_config = {
            "source": version_dir.parents[2].name,
            "categories": version_dir.parents[1].name.split("_"),
            "resolution": int(version_dir.parent.name.removeprefix("res")),
            "version": version_dir.name,
        }

    categories = (
        dataset_config["categories"]
        if "categories" in dataset_config
        else [dataset_config["category"]]
    )
    if grids_override is not None and len(categories) != 1:
        raise ValueError("--grids-path can only override a single-category model.")

    for category in categories:
        root = category_dir(dataset_config["source"], category, full_grid=True)
        grid_dir = versioned_dir(
            res_dir(root, dataset_config["resolution"]), dataset_config["version"]
        )
        grids_path = grids_override or grid_dir / "occupancy_grid.npy"
        # Older runs saved their own splits. New datasets store them beside the grids.
        split_path = run_dir / "splits" / category / "split_indices.npz"
        if not split_path.exists():
            split_path = grids_path.with_name("split_indices.npz")
        grids, indices = _load_grid_split(grids_path, split_path, split)
        yield category, grids_path, grids, indices


def load_unet_checkpoint(unet_path: Path) -> dict:
    checkpoint = torch.load(unet_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_config") is None or "model_state_dict" not in checkpoint:
        raise ValueError(f"{unet_path} must be a U-Net checkpoint such as best.pt.")
    return checkpoint


def _reconstruction_callback(checkpoint: dict, device: torch.device):
    unet = UNet(**checkpoint["model_config"])
    unet.load_state_dict(checkpoint["model_state_dict"])
    unet.to(device).eval()

    @torch.inference_mode()
    def predict_occupancy(evidence: np.ndarray) -> np.ndarray:
        # evidence: (B, 3, H, W), Kanäle [occupied, free, unknown]
        x = torch.as_tensor(evidence, dtype=torch.float32, device=device)
        logits = unet(x)  # (B, 1, H, W)

        # Batch-Achse behalten, den einzelnen Ausgabekanal entfernen.
        return logits[:, 0].sigmoid().cpu().numpy()  # (B, H, W)

    return predict_occupancy


def make_reconstruction_callback(
    unet_path: Path, device: torch.device, *, checkpoint: dict | None = None
):
    if checkpoint is None:
        checkpoint = load_unet_checkpoint(unet_path.expanduser())
    return _reconstruction_callback(checkpoint, device)


_reconstruction_loss_fn = BCEDiceLoss()


def loss_from_probabilities(probabilities: Tensor, targets: Tensor) -> Tensor:
    return _reconstruction_loss_fn(torch.logit(probabilities, eps=1e-6), targets)


class PPOTrainer:
    def __init__(self, config: TrainConfig, envs: TactexEnv, eval_env: TactexEnv):
        self.config = config
        self.envs = envs
        self.eval_env = eval_env
        # self.run_name = (
        #     f"{config.wandb.project}_seed{config.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        # )

        self.device = torch.device(config.device)

        self.reconstruction_metrics = build_metrics(
            loss_fn=loss_from_probabilities, threshold=0.5
        ).to(self.device)

        self.num_envs = self.envs.num_envs

        # self.action_shape = self.envs.single_action_space.shape

        self.observation_space = self.envs.single_observation_space
        actor_observation_keys = config.algorithm.actor_observation_keys
        critic_observation_keys = config.algorithm.critic_observation_keys

        self.batch_size = config.env.num_envs * config.algorithm.n_steps

        self.num_steps_per_rollout = config.algorithm.n_steps

        self.episode_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self.recent_returns: deque[float] = deque(maxlen=100)
        self.recent_lengths: deque[int] = deque(maxlen=100)

        self.actor = ActorNetwork(
            observation_space=self.observation_space,
            observation_keys=actor_observation_keys,
            radial_offset=config.algorithm.radial_offset,
        ).to(self.device)
        self.critic = CriticNetwork(
            observation_space=self.observation_space,
            observation_keys=critic_observation_keys,
        ).to(self.device)

        self.optimizer, self.lr_scheduler = create_optimizer(
            actor=self.actor,
            critic=self.critic,
            num_rollouts=config.algorithm.num_rollouts,
            initial_lr=config.algorithm.learning_rate,
            end_lr=config.algorithm.end_lr,
        )

        if self.batch_size % config.algorithm.num_minibatches != 0:
            raise ValueError(
                f"Batch size {self.batch_size} is not divisible by number of minibatches {config.algorithm.num_minibatches}"
            )
        self.buffer = RolloutBuffer(
            num_envs=self.num_envs,
            batch_size=self.batch_size,
            minibatch_size=self.batch_size // config.algorithm.num_minibatches,
            epochs_per_rollout=config.algorithm.epochs_per_rollout,
            rng=torch.Generator(device=self.device).manual_seed(config.seed),
        )

        self.agent = PPOAgent(
            actor=self.actor,
            critic=self.critic,
            buffer=self.buffer,
            envs=self.envs,
            device=self.device,
        )

    @torch.no_grad()
    def rollout_phase(self) -> dict[str, float]:
        """
        Rollout phase: Collects new experiences from the environment and stores them in the buffer.
        Returns:
            IoU and contact metrics for the rollout and reconstruction metrics for completed episodes.
        """
        self.reconstruction_metrics.reset()
        step_ious: list[np.ndarray] = []
        final_ious: list[np.ndarray] = []
        ious_by_ray_count: dict[int, list[np.ndarray]] = {5: [], 10: []}
        contact_hits = 0
        for _ in range(self.num_steps_per_rollout):
            infos = self.agent.step_env()
            iou_per_env = infos["iou_per_env"]
            step_ious.append(iou_per_env)
            ray_count = infos["step"]
            if ray_count in ious_by_ray_count:
                ious_by_ray_count[ray_count].append(iou_per_env)
            contact_hits += np.count_nonzero(infos["contact_hit"])
            final_info = infos.get("final_info")
            # Only use the final_info if it is not None, otherwise skip to the next step.
            if final_info is None:
                continue

            # The normal observation already belongs to the next episode.
            finished = infos["_final_info"]
            final_ious.append(iou_per_env[finished])
            predictions = infos["final_observation"]["predictions"][finished]
            targets = final_info["ground_truth"][finished, None]
            self.reconstruction_metrics.update(
                torch.as_tensor(predictions, device=self.device),
                torch.as_tensor(targets, dtype=torch.long, device=self.device),
            )

        metrics = {
            "rollout/iou_mean": float(np.concatenate(step_ious).mean()),
            "rollout/contact_hit_rate": contact_hits / self.batch_size,
        }
        for ray_count, ious in ious_by_ray_count.items():
            if ious:
                metrics[f"rollout/iou_after_{ray_count}_rays"] = float(
                    np.concatenate(ious).mean()
                )
        if final_ious:
            episode_ious = np.concatenate(final_ious)
            metrics["rollout/final_iou_mean"] = float(episode_ious.mean())
            metrics["rollout/final_iou_std"] = float(episode_ious.std())
            metrics.update(
                {
                    f"train/{name}": value.item()
                    for name, value in self.reconstruction_metrics.compute().items()
                }
            )
        return metrics

    @torch.inference_mode()
    def validation_phase(self) -> dict[str, float]:
        eval_env = self.eval_env
        indices = np.arange(len(eval_env.dataset))
        if not len(indices):
            raise ValueError("Empty validation split.")
        iou = np.zeros(eval_env.max_rays)
        was_training = self.actor.training
        self.actor.eval()
        try:
            with torch.random.fork_rng():
                torch.manual_seed(VAL_SEED)
                for start in range(0, len(indices), eval_env.num_envs):
                    obs, _ = eval_env.reset(
                        indices=indices[start : start + eval_env.num_envs]
                    )
                    for step in range(eval_env.max_rays):
                        angles = self.agent.sample_angles(obs)
                        obs, *_ = eval_env.step(
                            eval_env.action_mapper.from_angles(angles)
                        )
                        iou[step] += grid_iou(
                            obs["predictions"][:, 0], eval_env.state.occupancy_grids
                        ).sum()
        finally:
            self.actor.train(was_training)
        iou /= len(indices)
        metrics = {
            "val/iou_mean": float(iou.mean()),
            "val/final_iou_mean": float(iou[-1]),
        }
        for step in (5, 10):
            if step <= eval_env.max_rays:
                metrics[f"val/iou_after_{step}_rays"] = float(iou[step - 1])
        return metrics

    def collect_episode_metrics(self) -> dict[str, float]:
        rewards = torch.stack(self.buffer.rewards).cpu().numpy()
        dones = torch.stack(self.buffer.dones).cpu().numpy()

        for step_rewards, step_dones in zip(rewards, dones, strict=True):
            self.episode_returns += step_rewards
            self.episode_lengths += 1

            self.recent_returns.extend(self.episode_returns[step_dones].tolist())
            self.recent_lengths.extend(self.episode_lengths[step_dones].tolist())
            self.episode_returns[step_dones] = 0
            self.episode_lengths[step_dones] = 0

        if not self.recent_returns:
            return {}

        return {
            "rollout/episode_return_mean": float(np.mean(self.recent_returns)),
            "rollout/episode_return_std": float(np.std(self.recent_returns)),
            "rollout/ep_len_mean": float(np.mean(self.recent_lengths)),
        }

    def compute_ppo_objectives(
        self, minibatch: RolloutMinibatch
    ) -> tuple[Tensor, dict[str, Tensor]]:
        angle_distribution = self.agent.actor(minibatch.observations)
        values = self.agent.critic(minibatch.observations)
        log_ratio = angle_distribution.log_prob(minibatch.actions) - minibatch.log_probs
        ratio = log_ratio.exp()
        clip_eps = self.config.algorithm.clip_eps

        clipped_surrogate_objective = calc_clipped_surrogated_objective(
            ratio=ratio,
            minibatch_advantages=minibatch.advantages,
            clip_eps=clip_eps,
            eps=self.config.algorithm.eps,
        )

        critic_loss = calc_value_func_loss(
            values=values,
            minibatch_returns=minibatch.returns,
            vf_coeff=1.0,
        )
        value_func_loss = self.config.algorithm.vf_coeff * critic_loss
        entropy = calc_von_mises_entropy(angle_distribution)
        entropy_bonus = self.config.algorithm.ent_coef * entropy

        total_objective = clipped_surrogate_objective - value_func_loss + entropy_bonus

        with torch.no_grad():
            approx_kl = (log_ratio.expm1() - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > clip_eps).float().mean()

        return total_objective, {
            "train/actor_loss": -clipped_surrogate_objective.detach(),
            "train/critic_loss": critic_loss.detach(),
            "train/entropy": entropy.detach(),
            "train/approx_kl": approx_kl,
            "train/clip_fraction": clip_fraction,
            "train/total_objective": total_objective.detach(),
            "train/value_func_loss": value_func_loss.detach(),
            "train/entropy_bonus": entropy_bonus.detach(),
            "train/advantage_mean": minibatch.advantages.mean().detach(),
        }

    def learning_phase(self) -> dict[str, float]:
        """
        Learning phase: Updates the policy and value networks using the experiences stored in the buffer.
            - Generates minibatches from buffer
            - Computes objective functions (policy loss, value loss, entropy bonus) and performs optimization step
            - Clips gradient
            - Takes learning rate step
        """

        minibatches = self.agent.get_minibatches(
            gamma=self.config.algorithm.gamma,
            gae_lambda=self.config.algorithm.gae_lambda,
        )
        minibatch_metrics = []
        for minibatch in minibatches:
            objective, metrics = self.compute_ppo_objectives(minibatch)
            minibatch_metrics.append(metrics)
            objective.backward()
            nn.utils.clip_grad_norm_(
                list(self.agent.actor.parameters())
                + list(self.agent.critic.parameters()),
                max_norm=self.config.algorithm.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
        self.lr_scheduler.step()

        num_minibatches = self.config.algorithm.num_minibatches
        last_epoch_metrics = minibatch_metrics[-num_minibatches:]
        metrics = {}
        for name in minibatch_metrics[0]:
            batches = (
                last_epoch_metrics
                if name in ("train/approx_kl", "train/clip_fraction")
                else minibatch_metrics
            )
            metrics[name] = (
                torch.stack([batch[name] for batch in batches]).mean().item()
            )

        # Each sample appears once in the first epoch. The value residual is the advantage.
        first_epoch = minibatches[:num_minibatches]
        returns = torch.cat([batch.returns for batch in first_epoch])
        advantages = torch.cat([batch.advantages for batch in first_epoch])
        return_variance = returns.var(correction=0).item()
        if return_variance > 0:
            metrics["train/explained_variance"] = (
                1.0 - advantages.var(correction=0).item() / return_variance
            )
        return metrics

    def _save_actor(self, path: Path) -> None:
        """Publish only complete checkpoints, even if training is interrupted."""
        checkpoint = {
            "model_state_dict": {
                key: value.cpu() for key, value in self.actor.state_dict().items()
            },
            "in_channels": self.actor.in_channels,
            "radial_offset": self.actor.radial_offset,
        }
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            torch.save(checkpoint, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def train(
        self, wandb_run: wandb.Run | None = None, logger: Logger | None = None
    ) -> None:
        """Collect a rollout and update the policy once per training iteration."""

        run = wandb_run

        start_time = time.perf_counter()
        start_step = self.agent.step

        num_rollouts = self.config.algorithm.num_rollouts
        tqdm.write(
            f"Custom PPO: training for {num_rollouts * self.batch_size} timesteps."
        )
        val_every = self.config.algorithm.val_every
        best_iou = -1.0
        run_name = (run.name if run is not None else None) or self.config.name
        actor_dir = get_settings().models_root / "ppo_custom" / run_name
        actor_dir.mkdir(parents=True, exist_ok=True)
        actor_path = actor_dir / "best.pt"
        progress_bar = tqdm(
            range(1, num_rollouts + 1), desc="PPO training", unit="rollout"
        )
        for rollout in progress_bar:
            rollout_metrics = self.rollout_phase()
            episode_metrics = self.collect_episode_metrics()
            episode_metrics["rollout/reward_mean"] = (
                torch.stack(self.buffer.rewards).mean().item()
            )

            num_timesteps = self.agent.step * self.num_envs
            collected_steps = (self.agent.step - start_step) * self.num_envs
            fps = int(collected_steps / (time.perf_counter() - start_time))

            # Diese LR wird für das anstehende Update verwendet.
            learning_rate = self.optimizer.param_groups[0]["lr"]
            learning_metrics = self.learning_phase()
            if val_every and (rollout % val_every == 0 or rollout == num_rollouts):
                rollout_metrics.update(self.validation_phase())
                score = rollout_metrics["val/final_iou_mean"]
                if score > best_iou:
                    self._save_actor(actor_path)
                    best_iou = score

            progress_bar.set_postfix(
                steps=num_timesteps,
                fps=fps,
                learning_rate=f"{learning_rate:.6f}",
            )

            if logger is not None:
                logger.record("time/fps", fps)
                logger.record("train/learning_rate", learning_rate)
                logger.record("train/clip_range", self.config.algorithm.clip_eps)

                for metrics in (rollout_metrics, episode_metrics, learning_metrics):
                    for name, value in metrics.items():
                        logger.record(name, value)

                logger.dump(step=num_timesteps)

        if best_iou == -1.0:
            actor_path = actor_dir / "ppo_actor.pt"
            self._save_actor(actor_path)
        if run is not None:
            artifact = wandb.Artifact(f"ppo-actor-{run.id}", type="model")
            artifact.add_file(str(actor_path))
            run.log_artifact(artifact, aliases=["latest"])
