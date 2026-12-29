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
uv run python -m tactex.shapes.shapenet.cli --config configs/datasets/v1/shapenet/airplane.yaml configs/datasets/v1/shapenet/guitar.yaml configs/datasets/v1/shapenet/knife.yaml configs/datasets/v1/shapenet/mug.yaml
```

| Source | Shapes | Images |
|---|---|---|
| Primitives | circle, rectangle, triangle, polygon, capsule, blob, ellipse, arc | 38,250 |
| ShapeNet | airplane, guitar, knife, mug | 40,864 |

### Output

Each shape or category is split into train, validation and test sets (80/10/10) and saved to its own folder. ShapeNet folders are named after the category ID, e.g. `02691156` for airplane.

```
data/datasets/<name>/res064/v001/
├── train.npy, val.npy, test.npy   # boolean arrays of shape (N, 64, 64)
├── splits.json                    # which samples or objects are in each split
└── metadata.json                  # the settings used to generate the data
```

Existing data is never overwritten. If a dataset with the same seed already exists, the command stops with an error. Delete its folder to regenerate it from scratch, or pass `--allow-seed-reuse` to save the new data as the next version (`v002`, ...).
