import re
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from tactex.paths import category_dir, res_dir, versioned_dir
from tactex.reconstruction.losses import BCEDiceLoss
from tactex.reconstruction.metrics import build_metrics
from tactex.reconstruction.unet import UNet
from tactex.rl.config import CustomPPOConfig
from tactex.rl.custom_ppo.buffer import RolloutMinibatch
from tactex.rl.custom_ppo.ppo import PPOAgent
from tactex.rl.custom_ppo.ppo_objectives import (
    calc_clipped_surrogated_objective,
    calc_value_func_loss,
    calc_von_mises_entropy,
)
from tactex.rl.custom_ppo.utils import grid_iou
from tactex.rl.env import TactexEnv
from tactex.rl.metrics import (
    RECONSTRUCTION_METRICS,
    ROLLOUT_IOU_BY_RAY_COUNT,
    VAL_IOU_BY_RAY_COUNT,
    PPOMetric,
)
from tactex.settings import VAL_SEED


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
    def __init__(
        self,
        config: CustomPPOConfig,
        agent: PPOAgent,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
    ):
        self.config = config
        self.agent = agent
        self.actor = agent.actor
        self.critic = agent.critic
        self.buffer = agent.buffer
        self.envs = agent.envs
        self.device = agent.device
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.num_envs = self.envs.num_envs
        self.num_steps_per_rollout = config.n_steps
        self.batch_size = self.num_envs * config.n_steps
        self.completed_rollouts = 0
        self.best_iou = -float("inf")
        self.reconstruction_metrics = build_metrics(
            loss_fn=loss_from_probabilities,
            threshold=0.5,
            metrics=list(RECONSTRUCTION_METRICS),
        ).to(self.device)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self.recent_returns: deque[float] = deque(maxlen=100)
        self.recent_lengths: deque[int] = deque(maxlen=100)

    @torch.no_grad()
    def rollout_phase(self) -> dict[PPOMetric, float]:
        """
        Rollout phase: Collects new experiences from the environment and stores them in the buffer.
        Returns:
            IoU and contact metrics for the rollout and reconstruction metrics for completed episodes.
        """
        self.reconstruction_metrics.reset()
        step_ious: list[np.ndarray] = []
        final_ious: list[np.ndarray] = []
        ious_by_ray_count: dict[int, list[np.ndarray]] = {
            count: [] for count in ROLLOUT_IOU_BY_RAY_COUNT
        }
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
            PPOMetric.ROLLOUT_IOU_MEAN: float(np.concatenate(step_ious).mean()),
            PPOMetric.ROLLOUT_CONTACT_HIT_RATE: contact_hits / self.batch_size,
        }
        for ray_count, ious in ious_by_ray_count.items():
            if ious:
                metrics[ROLLOUT_IOU_BY_RAY_COUNT[ray_count]] = float(
                    np.concatenate(ious).mean()
                )
        if final_ious:
            episode_ious = np.concatenate(final_ious)
            metrics[PPOMetric.ROLLOUT_FINAL_IOU_MEAN] = float(episode_ious.mean())
            metrics[PPOMetric.ROLLOUT_FINAL_IOU_STD] = float(episode_ious.std())
            metrics.update(
                {
                    RECONSTRUCTION_METRICS[name]: value.item()
                    for name, value in self.reconstruction_metrics.compute().items()
                }
            )
        return metrics

    @torch.inference_mode()
    def validation_phase(self, eval_env: TactexEnv) -> dict[PPOMetric, float]:
        """Evaluate the policy on the validation split.

        Args:
            eval_env: Evaluation environment.

        Returns:
            Mean IoU over all rays and at selected ray counts.
        """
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
                            eval_env.action_mapper.from_custom_ppo_angles(angles)
                        )
                        iou[step] += grid_iou(
                            obs["predictions"][:, 0], eval_env.state.occupancy_grids
                        ).sum()
        finally:
            self.actor.train(was_training)
        iou /= len(indices)
        metrics = {
            PPOMetric.VAL_IOU_MEAN: float(iou.mean()),
            PPOMetric.VAL_FINAL_IOU_MEAN: float(iou[-1]),
        }
        for step, key in VAL_IOU_BY_RAY_COUNT.items():
            if step <= eval_env.max_rays:
                metrics[key] = float(iou[step - 1])
        return metrics

    def collect_episode_metrics(self) -> dict[PPOMetric, float]:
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
            PPOMetric.ROLLOUT_EPISODE_RETURN_MEAN: float(np.mean(self.recent_returns)),
            PPOMetric.ROLLOUT_EPISODE_RETURN_STD: float(np.std(self.recent_returns)),
            PPOMetric.ROLLOUT_EP_LEN_MEAN: float(np.mean(self.recent_lengths)),
        }

    def compute_ppo_objectives(
        self, minibatch: RolloutMinibatch
    ) -> tuple[Tensor, dict[PPOMetric, Tensor]]:
        angle_distribution = self.agent.actor(minibatch.observations)
        values = self.agent.critic(minibatch.observations)
        log_ratio = angle_distribution.log_prob(minibatch.actions) - minibatch.log_probs
        ratio = log_ratio.exp()
        clip_eps = self.config.clip_eps

        clipped_surrogate_objective = calc_clipped_surrogated_objective(
            ratio=ratio,
            minibatch_advantages=minibatch.advantages,
            clip_eps=clip_eps,
            eps=self.config.eps,
        )

        critic_loss = calc_value_func_loss(
            values=values,
            minibatch_returns=minibatch.returns,
            vf_coeff=1.0,
        )
        value_func_loss = self.config.vf_coeff * critic_loss
        entropy = calc_von_mises_entropy(angle_distribution)
        entropy_bonus = self.config.ent_coef * entropy

        total_objective = clipped_surrogate_objective - value_func_loss + entropy_bonus

        with torch.no_grad():
            approx_kl = (log_ratio.expm1() - log_ratio).mean()
            clip_fraction = ((ratio - 1).abs() > clip_eps).float().mean()

        return total_objective, {
            PPOMetric.TRAIN_ACTOR_LOSS: -clipped_surrogate_objective.detach(),
            PPOMetric.TRAIN_CRITIC_LOSS: critic_loss.detach(),
            PPOMetric.TRAIN_ENTROPY: entropy.detach(),
            PPOMetric.TRAIN_APPROX_KL: approx_kl,
            PPOMetric.TRAIN_CLIP_FRACTION: clip_fraction,
            PPOMetric.TRAIN_TOTAL_OBJECTIVE: total_objective.detach(),
            PPOMetric.TRAIN_VALUE_FUNC_LOSS: value_func_loss.detach(),
            PPOMetric.TRAIN_ENTROPY_BONUS: entropy_bonus.detach(),
            PPOMetric.TRAIN_ADVANTAGE_MEAN: minibatch.advantages.mean().detach(),
        }

    def learning_phase(self) -> dict[PPOMetric, float]:
        """
        Learning phase: Updates the policy and value networks using the experiences stored in the buffer.
            - Generates minibatches from buffer
            - Computes objective functions (policy loss, value loss, entropy bonus) and performs optimization step
            - Clips gradient
            - Takes learning rate step
        """

        minibatches = self.agent.get_minibatches(
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        minibatch_metrics = []
        for minibatch in minibatches:
            objective, metrics = self.compute_ppo_objectives(minibatch)
            minibatch_metrics.append(metrics)
            objective.backward()
            nn.utils.clip_grad_norm_(
                list(self.agent.actor.parameters())
                + list(self.agent.critic.parameters()),
                max_norm=self.config.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
        self.lr_scheduler.step()

        num_minibatches = self.config.num_minibatches
        last_epoch_metrics = minibatch_metrics[-num_minibatches:]
        metrics = {}
        for name in minibatch_metrics[0]:
            batches = (
                last_epoch_metrics
                if name in (PPOMetric.TRAIN_APPROX_KL, PPOMetric.TRAIN_CLIP_FRACTION)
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
            metrics[PPOMetric.TRAIN_EXPLAINED_VARIANCE] = (
                1.0 - advantages.var(correction=0).item() / return_variance
            )
        return metrics

    def train_rollout(self) -> dict[PPOMetric, float]:
        """Collect one rollout and update the policy, returning metrics to the manager."""
        metrics = self.rollout_phase()
        metrics.update(self.collect_episode_metrics())
        metrics[PPOMetric.ROLLOUT_REWARD_MEAN] = (
            torch.stack(self.buffer.rewards).mean().item()
        )
        metrics[PPOMetric.TRAIN_LEARNING_RATE] = self.optimizer.param_groups[0]["lr"]
        metrics[PPOMetric.TRAIN_CLIP_RANGE] = self.config.clip_eps
        metrics.update(self.learning_phase())
        self.completed_rollouts += 1
        return metrics

    def state_dict(self) -> dict:
        """Include the sample convention alongside the actor weights for inference."""
        return {
            "actor_state_dict": self.actor.state_dict(),
            "in_channels": self.actor.in_channels,
            "sample_space": self.envs.action_mapper.sample_space,
            "critic_state_dict": self.critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.lr_scheduler.state_dict(),
            "completed_rollouts": self.completed_rollouts,
            "agent_step": self.agent.step,
            "num_envs": self.num_envs,
            "best_iou": self.best_iou,
            "algorithm_config": self.config.model_dump(mode="json"),
            "buffer_rng_state": self.buffer.rng.get_state(),
        }

    def load_state_dict(self, checkpoint: dict) -> None:
        """Restore training state; collection starts with freshly reset environments."""
        if checkpoint.get("num_envs", self.num_envs) != self.num_envs:
            raise ValueError(
                "Resuming a training checkpoint requires the same num_envs."
            )
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        # Actor-only checkpoints initialize a new training run.
        if "critic_state_dict" not in checkpoint:
            return
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.completed_rollouts = checkpoint["completed_rollouts"]
        self.agent.step = checkpoint["agent_step"]
        self.best_iou = checkpoint["best_iou"]
        self.buffer.rng.set_state(checkpoint["buffer_rng_state"].cpu())
