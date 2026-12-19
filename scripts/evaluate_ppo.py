"""Compare a trained PPO actor with uniformly random rays on held-out grids."""

import argparse
from math import tau
from pathlib import Path

import numpy as np
import torch

from tactex.rl.environment import GridEnv
from tactex.rl.networks import ActorNetwork, PolicyInput
from tactex.rl.observation import ObservationMapper
from tactex.rl.ppo_dataclass import PPOArgs
from tactex.rl.trainer import (
    iter_grid_split,
    load_unet_checkpoint,
    make_reconstruction_callback,
)


@torch.inference_mode()
def evaluate(
    env: GridEnv,
    device: torch.device,
    rng: np.random.Generator,
    actor: ActorNetwork | None = None,
) -> tuple[float, float]:
    observation, _ = env.reset()
    for _ in range(env.max_rays):
        if actor is None:
            action = rng.uniform(0.0, tau, size=2).astype(np.float32)
        else:
            obs = torch.as_tensor(observation, dtype=torch.float32, device=device)
            # GridEnv exposes free, contact, prediction in that order.
            free, contact, pred = obs
            obs = torch.stack(
                (contact, free, 1 - free - contact, pred, 4 * pred * (1 - pred))
            )
            progress = obs.new_tensor([[env.num_rays / env.max_rays]])
            inputs = PolicyInput(obs.unsqueeze(0), progress)
            action = actor.predict_angles(inputs)[0].cpu().numpy()

        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return info["iou"], info["reconstruction_error"]
    raise RuntimeError("The evaluation episode exceeded its ray budget.")


def main() -> None:
    defaults = PPOArgs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-path", type=Path, default=Path("ppo_actor.pt"))
    parser.add_argument("--grids-path", type=Path, default=defaults.grids_path)
    parser.add_argument(
        "--unet-path",
        "--unet-checkpoint-path",
        type=Path,
        default=Path(defaults.unet_path),
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--max-rays", type=int, default=defaults.max_episode_steps)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()
    if args.episodes < 1 or args.max_rays < 1:
        parser.error("--episodes and --max-rays must be positive.")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    unet_path = args.unet_path.expanduser()
    unet_checkpoint = load_unet_checkpoint(unet_path)
    grids_override = args.grids_path.expanduser() if args.grids_path else None
    candidates = [
        (grids, int(index))
        for _, _, grids, indices in iter_grid_split(
            unet_path,
            unet_checkpoint.get("config", {}).get("dataset"),
            grids_override,
            split=args.split,
        )
        for index in indices
    ]
    chosen = rng.choice(
        len(candidates), size=min(args.episodes, len(candidates)), replace=False
    )

    checkpoint = torch.load(
        args.actor_path.expanduser(), map_location="cpu", weights_only=True
    )
    keys = ["traversal_grids", "predictions", "uncertainties"]
    actor = ActorNetwork(ObservationMapper(candidates[0][0].shape[-1]).space, keys)
    actor.load_checkpoint(checkpoint)
    actor.to(device).eval()

    predict_batch = make_reconstruction_callback(
        unet_path, device, checkpoint=unet_checkpoint
    )

    def predict_single(evidence: np.ndarray) -> np.ndarray:
        return predict_batch(evidence[None])[0]

    scores = {"PPO": [], "Random": []}
    for selected in chosen:
        grids, index = candidates[selected]
        # Both resets select the same grid so both policies get the same task.
        env = GridEnv(
            grids[index : index + 1],
            max_rays=args.max_rays,
            reconstruction=predict_single,
        )
        try:
            scores["PPO"].append(evaluate(env, device, rng, actor))
            scores["Random"].append(evaluate(env, device, rng))
        finally:
            env.close()

    print(
        f"{args.split} split: {len(chosen)} grids, {args.max_rays} rays per grid and policy"
    )
    for policy, results in scores.items():
        iou, mse = np.mean(results, axis=0)
        print(f"{policy:6s}  final IoU: {iou:.4f}  final MSE: {mse:.6f}")


if __name__ == "__main__":
    main()
