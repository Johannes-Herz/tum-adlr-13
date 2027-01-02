# tactile-exploration-of-objects

## Datasets

The datasets consist of 2D occupancy grids (64×64). They come from two sources:

- **Primitives:** generated shapes such as circles, polygons and blobs
- **ShapeNet:** 2D silhouettes of 3D objects

You can generate them yourself with the commands below. Run everything from the project root.

### Setup

1. Install the dependencies with [uv](https://docs.astral.sh/uv/):

   ```bash
   uv sync
   ```

2. For ShapeNet only: request access to [ShapeNetCore](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) on Hugging Face, then add your token to a `.env` file in the project root:

   ```bash
   TACTEX_HF_TOKEN=<your token>
   ```

### Generate a dataset

Each dataset is described by a config file. Pass the one you want to the matching command:

```bash
# Primitives
uv run python -m tactex.shapes.primitives.cli --config <config.yaml>

# ShapeNet (downloads and extracts missing categories first)
uv run python -m tactex.shapes.shapenet.cli --config <config.yaml> [<config.yaml> ...]
```

### Regenerate dataset v1

All v1 configs are in [`configs/datasets/v1`](configs/datasets/v1). Every shape is centered, and ShapeNet objects are not tilted.

```bash
uv run python -m tactex.shapes.primitives.cli --config configs/datasets/v1/primitives.yaml
uv run python -m tactex.shapes.shapenet.cli --config configs/datasets/v1/shapenet/airplane.yaml configs/datasets/v1/shapenet/chair.yaml configs/datasets/v1/shapenet/guitar.yaml configs/datasets/v1/shapenet/jar.yaml configs/datasets/v1/shapenet/knife.yaml configs/datasets/v1/shapenet/mug.yaml configs/datasets/v1/shapenet/pistol.yaml configs/datasets/v1/shapenet/skateboard.yaml
```

| Source | Shapes | Images |
|---|---|---|
| Primitives | circle, rectangle, triangle, polygon, capsule, blob, ellipse, arc | 38,250 |
| ShapeNet | airplane, chair, guitar, jar, knife, mug, pistol, skateboard | 81,159 |

### Output

Each shape or category is split into train, validation and test sets (80/10/10) and saved to its own folder. ShapeNet folders are named after the category ID, e.g. `02691156` for airplane.

```
data/datasets/<name>/res064/v001/
├── train.npy, val.npy, test.npy   # boolean arrays of shape (N, 64, 64)
├── splits.json                    # which samples or objects are in each split
└── metadata.json                  # the settings used to generate the data
```

Existing data is never overwritten. If a dataset with the same seed already exists, the command stops with an error. Delete its folder to regenerate it from scratch, or pass `--allow-seed-reuse` to save the new data as the next version (`v002`, ...).

## Models

The reconstruction model predicts the full 64×64 shape from the cells observed by a set of rays. There are two architectures:

- **`unet`:** a standard U-Net
- **`resunet`:** a U-Net with residual blocks

Their configs are in [`configs/reconstruction/data-v1`](configs/reconstruction/data-v1) and use all of dataset v1, so generate it first (see [above](#regenerate-dataset-v1)). There is one folder per way of sampling the training rays, explained in its [README](configs/reconstruction/data-v1/README.md):

- **`aimed-0`:** all rays are fully random
- **`aimed-75`:** 75% of the rays are aimed at the grid

The commands below use `aimed-75`.

### Setup

Runs are logged to [Weights & Biases](https://wandb.ai). Add your API key to the `.env` file:

```bash
TACTEX_WANDB_KEY=<your key>
```

The configs expect an NVIDIA GPU (`device: cuda`).

### 1. Find good hyperparameters

Each sweep tries up to 40 random configurations on part of the training data and stops weak ones early. You can stop it at any time: finished runs stay in W&B. Sweep runs do not save checkpoints.

```bash
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/unet/sweep.yaml --sweep
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/resunet/sweep.yaml --sweep
```

Each config folder and architecture has its own W&B project, e.g. `reconstruction-resunet-data-v1-aimed-75`. Compare the runs by `val/boundary_f1_best`.

> Keep `batch_size`, `num_workers`, `max_rays`, `few_rays`, `few_rays_share` and `random_fraction` the same within a config folder. They determine the validation rays, so changing them makes scores incomparable. For the same reason, `val/` scores cannot be compared between `aimed-0` and `aimed-75`.

### 2. Compare the best settings

The sweep uses only part of the data, so train the best settings on all data before choosing one. `train.py` accepts several configs and trains them one after another. If one fails, the others still run:

```bash
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/resunet/candidates/*.yaml
```

### 3. Train the final model

Copy the best values into the matching `train.yaml`, then run:

```bash
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/unet/train.yaml
uv run python scripts/training/train.py reconstruction configs/reconstruction/data-v1/aimed-75/resunet/train.yaml
```

Checkpoints are saved to `models/reconstruction/<W&B project>/<run id>/` and uploaded to W&B when training ends:

- `best.pt`: the epoch with the best `early_stopping_metric` (`val/boundary_f1_best` in the v1 configs). Its probability threshold is stored in the checkpoint under `["metrics"]["val/best_threshold"]`
- `latest.pt`: the most recent save (every 5 epochs)

RL runs use the same layout under `models/rl/`, with `best.zip` and `latest.zip`. Runs without W&B use the dataset names instead of the project.

### 4. Evaluate models

Test models on the same shapes and rays. `--models` takes project folders (all their runs with a `best.pt`) or single run folders inside `models/reconstruction/`:

```bash
uv run python scripts/evaluation/evaluate.py reconstruction configs/evaluation/reconstruction.yaml --models reconstruction-resunet-data-v1-aimed-75
```

Results are saved to `evaluations/reconstruction/<W&B project>/<run id>/<name>/`, where `name` comes from the config:

- `scores.csv`: average scores per category, ray type and number of rays
- `best.npz`: scores of every single shape
- `config.yaml`: the settings used

Models that are already evaluated are skipped, unless their `best.pt` has changed. Use `--force` to evaluate them again, e.g. after changing the evaluation code. Use a new `name` when changing the config.

### 5. Use a trained model

Set `ckpt_path` in a config to a path relative to `models/`, or to a W&B reference:

```yaml
ckpt_path: wandb://<entity>/<project>/<run id>:best  # or :latest
```

If the checkpoint is already in the folder above, whether trained here or downloaded earlier, it is loaded from disk without contacting W&B. Otherwise it is downloaded there first. Local files are not checked for updates: delete the file to download it again.
