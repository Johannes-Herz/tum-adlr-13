import argparse
import os
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from torch import optim
from torchmetrics import MetricCollection
from wandb.sdk.lib.runid import generate_id

import wandb
from tactex.data.split import load_dataset_splits
from tactex.paths import res_dir, versioned_dir
from tactex.reconstruction.callbacks import Checkpointer, WandBRun
from tactex.reconstruction.data import build_dataloader
from tactex.reconstruction.losses import BCEDiceLoss
from tactex.reconstruction.metrics import build_metrics, build_trackers
from tactex.reconstruction.resunet import ResidualUNet
from tactex.reconstruction.training import train
from tactex.reconstruction.unet import UNet
from tactex.settings import get_settings


def build_model(config: dict, trial=None) -> torch.nn.Module:
    """Use the same architecture selection for regular runs and sweep trials."""
    params = config if trial is None else trial
    kwargs = dict(
        in_channels=3,
        out_channels=1,
        base_width=params["width"],
        depth=params["depth"],
        kernel_size=params["kernel_size"],
    )
    model_type = config.get("model_type", "unet")
    if model_type == "resunet":
        return ResidualUNet.from_depth(**kwargs, n_blocks=config.get("n_blocks", 1))
    if model_type == "unet":
        return UNet.from_depth(**kwargs)
    raise ValueError(f"Unsupported model type {model_type!r}")


def model_output_dir(
    config: dict, models_root: Path, run_name: str, run_id: str
) -> Path:
    """
    Save trained models in a file structure analogues to the input dataset
    """
    categories = (
        config["categories"] if "categories" in config else [config["category"]]
    )
    output_dir = models_root / config["source"] / "_".join(categories)
    output_dir = res_dir(output_dir, config["resolution"])
    output_dir = versioned_dir(output_dir, config["version"])
    # output_dir = new_versioned_dir(output_dir / "unet")
    output_dir = output_dir / f"{run_name}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "train_unet.yaml",
    )
    parser.add_argument(
        "--resume", type=Path, help="Pfad zu latest checkpoint (.pt file)."
    )
    parser.add_argument("--sweep", action="store_true", help="Run a W&B sweep")
    args = parser.parse_args()
    if args.sweep and args.resume is not None:
        parser.error("--sweep and --resume cannot be used together.")

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise TypeError("Config must be a YAML mapping.")

    settings = get_settings()

    device_name = config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    device = torch.device(device_name)
    print(f"Run on device: {device}")

    checkpoint = None
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)

    use_wandb = config.get("wandb", True)
    if args.sweep and not use_wandb:
        parser.error("--sweep requires wandb: true")
    if use_wandb and settings.wandb_key is not None:
        os.environ.setdefault("WANDB_API_KEY", settings.wandb_key.get_secret_value())
    if use_wandb and not os.environ.get("WANDB_API_KEY"):
        parser.error("Set WANDB_API_KEY or TACTEX_WANDB_KEY, or use wandb: false")

    models_root = settings.models_root

    train_dataset, val_dataset, _ = load_dataset_splits(
        config["dataset"], model_path=None, split_types=["train", "val"]
    )

    if checkpoint is None:
        wandb_run_id = generate_id()
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + wandb_run_id
        output_dir = model_output_dir(
            config=config["dataset"],
            models_root=models_root,
            run_name=config["run_name"],
            run_id=run_id,
        )
    else:
        wandb_run_id = checkpoint["wandb_run_id"]
        run_id = checkpoint["run_id"]
        output_dir = args.resume.resolve().parents[1]  ### Check correct path again

    checkpoint_dir = output_dir / f"checkpoints_{run_id}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    ray_count_upper_bound = config["max_rays"] + 1
    train_dataloader = build_dataloader(
        dataset=train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        resolution=config["dataset"]["resolution"],
        max_rays=ray_count_upper_bound,
        name="train",
        seed=config["seed"],
        num_workers=config["num_workers"],
    )

    val_dataloader = build_dataloader(
        dataset=val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        resolution=config["dataset"]["resolution"],
        max_rays=ray_count_upper_bound,
        name="validation",
        seed=config["seed"],
        num_workers=config["num_workers"],
    )

    if args.sweep:
        val_batches = list(val_dataloader)

        def run_sweep():
            with WandBRun(resume=None) as wandb_run:
                trial = wandb_run.run.config

                model = build_model(config, trial).to(device)

                optimizer = optim.Adam(model.parameters(), lr=trial["learning_rate"])
                loss_fn = BCEDiceLoss()
                metrics = build_metrics(loss_fn=loss_fn, threshold=0.5)
                train_tracker, val_tracker = build_trackers(
                    metrics=metrics, device=device
                )
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
                )
                checkpointer = Checkpointer(
                    save_dir=output_dir / "sweep" / wandb_run.run.id,
                    every_n_epochs=5,
                    metric="val/iou_occ",
                    mode="max",
                    save_to_wandb=True,
                )

                train(
                    model=model,
                    train_dataloader=train_dataloader,
                    val_dataloader=val_batches,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    train_tracker=train_tracker,
                    val_tracker=val_tracker,
                    epochs=20,
                    device=device,
                    lr_scheduler=scheduler,
                    callbacks=[checkpointer, wandb_run],
                )

        sweep_config: dict = {
            "name": f"{config['run_name']}-sweep",
            "method": "random",
            "metric": {"name": "val/iou_occ", "goal": "maximize"},
            "early_terminate": {
                "type": "hyperband",
                "min_iter": 5,
            },
            "parameters": {
                "width": {"values": [16, 32, 64]},
                "depth": {"values": [3, 4, 5, 6]},
                "kernel_size": {"values": [3]},
                "learning_rate": {
                    "distribution": "log_uniform_values",
                    "min": 1e-5,
                    "max": 1e-2,
                },
            },
        }

        entity = config["wandb_entity"]
        project = config["wandb_project"]
        sweep_id = wandb.sweep(sweep_config, entity=entity, project=project)
        wandb.agent(
            sweep_id,
            function=run_sweep,
            count=20,
            entity=entity,
            project=project,
        )

        return

    model = build_model(config).to(device)

    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        BCEDiceLoss()
    )  # nn.BCEWithLogitsLoss()

    optimizer: optim.Adam = optim.Adam(
        params=model.parameters(), lr=config["learning_rate"]
    )
    metrics: MetricCollection = build_metrics(loss_fn=loss_fn, threshold=0.5)
    train_tracker, val_tracker = build_trackers(metrics=metrics, device=device)
    lr_scheduler: optim.lr_scheduler.ReduceLROnPlateau = (
        optim.lr_scheduler.ReduceLROnPlateau(
            optimizer=optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-6
        )
    )

    print(f"Start training {type(model).__name__}")

    completed_epochs = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        completed_epochs = checkpoint["epoch"]

    remaining_epochs = config["epochs"] - completed_epochs

    checkpoint_callback: Checkpointer = Checkpointer(
        save_dir=checkpoint_dir,
        every_n_epochs=1,
        metric="val/iou_occ",
        mode="max",
        save_to_wandb=use_wandb,
        run_metadata={
            "wandb_run_id": wandb_run_id,
            "run_id": run_id,
            "config": config,
        },
    )

    if checkpoint is not None:
        checkpoint_callback.best_metric = checkpoint.get("best_metric")

    run_context = (
        WandBRun(
            entity=config["wandb_entity"],
            project=config["wandb_project"],
            name=config["run_name"],
            id=wandb_run_id,
            resume="must" if checkpoint is not None else None,
            config=config if checkpoint is None else None,
        )
        if use_wandb
        else nullcontext()
    )
    with run_context as wandb_run:
        callbacks = [checkpoint_callback]
        if wandb_run is not None:
            callbacks.append(wandb_run)
        val_batches = list(val_dataloader)
        train(
            model=model,
            train_dataloader=train_dataloader,
            val_dataloader=val_batches,
            loss_fn=loss_fn,
            optimizer=optimizer,
            train_tracker=train_tracker,
            val_tracker=val_tracker,
            epochs=remaining_epochs,
            device=device,
            lr_scheduler=lr_scheduler,
            callbacks=callbacks,
            start_epoch=completed_epochs,
        )
        torch.save(model.state_dict(), output_dir / "model.pt")
    print(f"Model saved under {output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
