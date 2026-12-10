import re
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn
from tqdm import tqdm

import wandb
from tactex.paths import category_dir, res_dir, versioned_dir
from tactex.reconstruction.losses import BCEDiceLoss
from tactex.reconstruction.metrics import build_metrics
from tactex.reconstruction.unet import UNet
from tactex.rl.buffer import RolloutBuffer, RolloutMinibatch
from tactex.rl.environment import BatchedGridEnv
from tactex.rl.networks import ActorNetwork, CriticNetwork
from tactex.rl.ppo import PPOAgent
from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.ppo_objectives import (
    calc_clipped_surrogated_objective,
    calc_entropy_bonus,
    calc_value_func_loss,
)
from tactex.rl.training import create_optimizer
from tactex.settings import get_settings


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
                grids, indices = _load_grid_split(
                    grids_override, unet_path.with_name("split_indices.npz"), split
                )
                yield grids_override.stem, grids_override, grids, indices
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
        split_dir = run_dir if len(categories) == 1 else run_dir / "splits" / category
        grids, indices = _load_grid_split(
            grids_path, split_dir / "split_indices.npz", split
        )
        yield category, grids_path, grids, indices


def load_training_grids(
    unet_path: Path, dataset_config: dict | None, grids_override: Path | None
) -> np.ndarray:
    train_grids = [
        grids[indices]
        for _, _, grids, indices in iter_grid_split(
            unet_path, dataset_config, grids_override, split="train"
        )
    ]
    return train_grids[0] if len(train_grids) == 1 else np.concatenate(train_grids)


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
    def __init__(self, args: PPOArgs):
        self.args = args
        self.run_name = (
            f"{args.wandb_project}_seed{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
        )

        self.device = torch.device(args.device)

        self.reconstruction_metrics = build_metrics(
            loss_fn=loss_from_probabilities, threshold=0.5
        ).to(self.device)

        unet_path = Path(args.unet_path).expanduser()
        checkpoint = load_unet_checkpoint(unet_path)
        grids_override = Path(args.grids_path).expanduser() if args.grids_path else None
        grids = load_training_grids(
            unet_path, checkpoint.get("config", {}).get("dataset"), grids_override
        )
        reconstruction_callback = _reconstruction_callback(checkpoint, self.device)

        self.envs = BatchedGridEnv(
            num_envs=args.num_envs,
            grids=grids,
            max_rays=args.max_episode_steps,
            reconstruction=reconstruction_callback,
            reward_scale=args.reward_scale,
        )
        self.num_envs = self.envs.num_envs

        self.action_shape = self.envs.single_action_space.shape
        self.observation_shape = self.envs.single_observation_space.shape

        self.batch_size = args.num_envs * args.num_steps_per_rollout

        self.num_steps_per_rollout = args.num_steps_per_rollout

        self.actor = ActorNetwork(in_channels=self.observation_shape[0]).to(self.device)
        self.critic = CriticNetwork(in_channels=self.observation_shape[0]).to(
            self.device
        )
        self.optimizer, self.lr_scheduler = create_optimizer(
            actor=self.actor,
            critic=self.critic,
            num_rollouts=args.num_rollouts,
            initial_lr=args.initial_lr,
            end_lr=args.end_lr,
        )

        if self.batch_size % args.num_minibatches != 0:
            raise ValueError(
                f"Batch size {self.batch_size} is not divisible by number of minibatches {args.num_minibatches}"
            )
        self.buffer = RolloutBuffer(
            num_envs=self.num_envs,
            batch_size=self.batch_size,
            minibatch_size=self.batch_size // args.num_minibatches,
            epochs_per_rollout=args.epochs_per_rollout,
            rng=torch.Generator(device=self.device).manual_seed(args.seed),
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
            A dictionary containing the reconstruction metrics for the completed episodes.
        """
        self.reconstruction_metrics.reset()
        completed_episode = False
        for _ in range(self.num_steps_per_rollout):
            infos = self.agent.step_env()
            final_info = infos.get("final_info")
            # Only use the final_info if it is not None, otherwise skip to the next step.
            if final_info is None:
                continue

            # The normal observation already belongs to the next episode.
            finished = infos["_final_info"]
            predictions = infos["final_observation"][finished, 2:3]
            targets = final_info["ground_truth"][finished, None]
            self.reconstruction_metrics.update(
                torch.as_tensor(predictions, device=self.device),
                torch.as_tensor(targets, dtype=torch.long, device=self.device),
            )
            completed_episode = True

        if not completed_episode:
            return {}
        return {
            f"train/{name}": value.item()
            for name, value in self.reconstruction_metrics.compute().items()
        }

    def compute_ppo_objectives(self, minibatch: RolloutMinibatch) -> Float[Tensor, ""]:
        angle_distribution = self.agent.actor(minibatch.observations)
        values = self.agent.critic(minibatch.observations)

        clipped_surrogate_objective = calc_clipped_surrogated_objective(
            dist=angle_distribution,
            minibatch_actions=minibatch.actions,
            minibatch_advantages=minibatch.advantages,
            minibatch_log_probs=minibatch.log_probs,
            clip_eps=self.args.clip_eps,
            eps=self.args.eps,
        )

        value_func_loss = calc_value_func_loss(
            values=values,
            minibatch_returns=minibatch.returns,
            vf_coeff=self.args.vf_coeff,
        )

        entropy_bonus = calc_entropy_bonus(
            dist=angle_distribution,
            entropy_coeff=self.args.entropy_coeff,
        )

        total_objective = clipped_surrogate_objective - value_func_loss + entropy_bonus

        return total_objective

    def learning_phase(self) -> None:
        """
        Learning phase: Updates the policy and value networks using the experiences stored in the buffer.
            - Generates minibatches from buffer
            - Computes objective functions (policy loss, value loss, entropy bonus) and performs optimization step
            - Clips gradient
            - Takes learning rate step
        """

        minibatches = self.agent.get_minibatches(
            gamma=self.args.gamma, gae_lambda=self.args.gae_lambda
        )
        for minibatch in minibatches:
            objective = self.compute_ppo_objectives(minibatch)
            objective.backward()
            nn.utils.clip_grad_norm_(
                list(self.agent.actor.parameters())
                + list(self.agent.critic.parameters()),
                max_norm=self.args.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
        self.lr_scheduler.step()

    def train(self) -> None:
        """Collect a rollout and update the policy once per training iteration."""
        run_context = nullcontext()
        if self.args.use_wandb:
            wandb_key = get_settings().wandb_key
            if wandb_key is not None:
                wandb.login(key=wandb_key.get_secret_value())
            run_context = wandb.init(
                project=self.args.wandb_project,
                entity=self.args.wandb_entity,
                name=self.run_name,
                config=asdict(self.args),
            )

        start_time = time.perf_counter()
        start_step = self.agent.step

        with run_context as run:
            if run is not None:
                run.define_metric("train/env_steps")
                run.define_metric(
                    "train/*",
                    step_metric="train/env_steps",
                )

            progress_bar = tqdm(
                range(1, self.args.num_rollouts + 1),
                desc="PPO training",
                unit="rollout",
            )
            for rollout in progress_bar:
                rollout_metrics = self.rollout_phase()
                self.learning_phase()

                env_steps = self.agent.step
                elapsed_time = time.perf_counter() - start_time
                steps_per_second = (env_steps - start_step) / elapsed_time
                learning_rate = self.lr_scheduler.get_last_lr()[0]

                progress_bar.set_postfix(
                    steps=env_steps,
                    steps_per_second=f"{steps_per_second:.2f}",
                    learning_rate=f"{learning_rate:.6f}",
                )

                if run is not None:
                    run.log(
                        {
                            "train/rollout": rollout,
                            "train/env_steps": env_steps,
                            "train/learning_rate": learning_rate,
                            "train/steps_per_second": steps_per_second,
                            "train/elapsed_time": elapsed_time,
                            **rollout_metrics,
                        },
                        step=rollout,
                    )

            actor_path = Path("ppo_actor.pt")
            torch.save(
                {
                    "model_state_dict": self.actor.state_dict(),
                    "in_channels": self.observation_shape[0],
                },
                actor_path,
            )
            if run is not None:
                artifact = wandb.Artifact(f"ppo-actor-{run.id}", type="model")
                artifact.add_file(str(actor_path))
                run.log_artifact(artifact, aliases=["latest"])
