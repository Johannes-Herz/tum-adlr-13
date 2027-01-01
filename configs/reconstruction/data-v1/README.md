# Reconstruction on dataset v1

These configs train a model that predicts a full 64×64 shape from what a few rays have observed. The RL agent later uses this model and has 20 rays per shape, so the model has to be good **with 20 rays or fewer**.

The first folder says **how the training rays are sampled**, the second **which model** is trained, and the file says **why**:

```
data-v1/
├── aimed-0/                 # all rays are fully random (baseline)
│   ├── resunet/
│   │   ├── sweep.yaml
│   │   └── train.yaml
│   └── unet/                # same two files
└── aimed-75/                # 75% of the rays are aimed at the grid
    ├── resunet/
    │   ├── sweep.yaml       # 1. search settings
    │   ├── candidates/      # 2. compare the best ones on all data
    │   └── train.yaml       # 3. train the final model
    └── unet/                # sweep.yaml and train.yaml
```

| File | Purpose |
|---|---|
| `sweep.yaml` | Find good hyperparameters (up to 40 short runs on part of the training data, no checkpoints) |
| `train.yaml` | Train the final model with the best values from the sweep |
| `candidates/` | The best sweep settings and a small model (width 16), each trained on all data for 50 epochs to choose the final one. Only in `aimed-75/resunet` |
| `timing.yaml` | Short run without W&B to measure where the time goes, see `notebooks/training.ipynb` |

The same file in `aimed-0` and `aimed-75` differs only in `random_fraction`, the run name and the W&B project, until you copy sweep results into a `train.yaml`. To try another mix, e.g. 50%, copy a folder to `aimed-50` and change these three.

The commands are in the [main README](../../../README.md#1-find-good-hyperparameters).

## Data

All configs use 8 primitives (arc, blob, capsule, circle, ellipse, polygon, rectangle, triangle) and 8 ShapeNet categories (airplane, chair, guitar, jar, knife, mug, pistol, skateboard).

## How the rays are sampled

New rays are drawn every time a shape is loaded, in two independent steps:

```mermaid
flowchart LR
    S[Shape] --> C{"How many rays?<br>(once per shape)"}
    C -->|"75%"| F["0–20 rays"]
    C -->|"25%"| M["21–100 rays"]
    F --> K{"Which kind?<br>(for every ray)"}
    M --> K
    K -->|"aimed-0: 0%<br>aimed-75: 75%"| A["Aimed"]
    K -->|"aimed-0: 100%<br>aimed-75: 25%"| R["Random"]
```

- **Aimed** rays always cross the grid. Their distance to the grid center is uniform between 0 and half the grid size. The shape itself is not used, so they can still miss it.
- **Random** rays connect two random points on the circle around the grid. About a quarter of them never enter the grid.

| Setting | Value | Meaning |
|---|---|---|
| `max_rays` | 100 | Most rays a shape can get |
| `few_rays` | 20 | Upper limit of the low ray counts; should match `env.max_rays` in the RL configs |
| `few_rays_share` | 0.75 | Share of shapes with 0 to `few_rays` rays |
| `random_fraction` | 1.0 in `aimed-0`, 0.25 in `aimed-75` | Share of random rays, for low and high ray counts alike |

**Why aimed rays?** They are closer to what an RL agent does. On the validation shapes, 26% of the rays hit the shape with `aimed-0` and 50% with `aimed-75`. A trained knife agent hit with 75% of its rays.

**Why still 25% random rays?** Agents miss too, especially at the start of training.

## What the sweeps search

| Parameter | UNet | Residual UNet |
|---|---|---|
| `model.depth` | 4, 5, 6 | 4, 5, 6 |
| `model.base_width` | 16, 32, 48 | 16, 32, 48 |
| `model.n_blocks` | 1, 2 | 1, 2 |
| `optimizer.lr` | 0.0001 to 0.003 (log) | same |
| `optimizer.weight_decay` | 0.00001 to 0.03 (log) | same |
| `loss.bce_weight` | 0.2 to 0.8 | same |
| `data.augment` | true, false | same |

To save time, the sweeps use at most 2,000 training shapes per dataset (29,800 of 95,432) but all validation shapes. The ranking can change with more data, so train the best 3 to 5 settings on all data before choosing one.

A sweep can be stopped at any time: all finished runs stay in W&B. If the best runs are all at the largest size (width 48, 2 blocks), search bigger models next.

Runs are compared by `val/boundary_f1_best`: the boundary F1 score at the best of 9 probability thresholds (0.30 to 0.70), chosen anew every epoch. With a fixed threshold of 0.5, models that are trained mostly with BCE would look worse than they are. `val/best_threshold` shows the chosen threshold, and `val/boundary_f1` is still the score at 0.5.

Weak runs are stopped after 6 or 18 of the 20 epochs.

The ray settings are **not** searched. They also determine the validation rays, so runs with different ray settings get different validation tasks and their `val/` scores cannot be compared. This also applies to `aimed-0` and `aimed-75`, which is why they have separate W&B projects. Within a folder, keep `batch_size` and `num_workers` identical too.

## Planned: do aimed rays help?

1. Run one sweep in `aimed-75`, since this is the model for RL.
2. Copy the best values into the `train.yaml` of **both** folders, so that the two models differ only in their training rays.
3. Train both models.

A separate sweep in `aimed-0` is only needed to see how good a model trained on random rays can get with its own hyperparameters.

Then test **both** models on **both** kinds of rays, with the same test shapes and the same rays:

| | Tested on random rays | Tested on aimed rays |
|---|---|---|
| **Trained with `aimed-0`** | | |
| **Trained with `aimed-75`** | | |

- Compare models **within a column**. Aimed rays reveal more of the shape, so scores in that column are higher for any model.
- Aimed training helps if the `aimed-75` model wins on aimed rays, especially with 1 to 20 rays. The random column shows whether that costs anything elsewhere.
- Use the test scores, not `val/boundary_f1_best`, because the two runs validate on different rays.
- Repeat with 2 or 3 seeds before trusting a small difference.
