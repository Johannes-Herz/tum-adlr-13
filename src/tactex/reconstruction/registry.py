from typing import Literal

import torch

from tactex.reconstruction.losses import BCEDiceLoss
from tactex.reconstruction.resunet import ResidualUNet
from tactex.reconstruction.unet import UNet

type LRSchedulerType = Literal["step", "reduce_on_plateau"]
LR_SCHEDULERS: dict[LRSchedulerType, type[torch.optim.lr_scheduler._LRScheduler]] = {
    "step": torch.optim.lr_scheduler.StepLR,
    "reduce_on_plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
}

type OptimizerType = Literal["sgd", "adam", "adamw"]
OPTIMIZERS: dict[OptimizerType, type[torch.optim.Optimizer]] = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
}

type LossType = Literal["bce", "bcedice"]
LOSSES: dict[LossType, type[torch.nn.Module]] = {
    "bce": torch.nn.BCEWithLogitsLoss,
    "bcedice": BCEDiceLoss,
}

type ModelType = Literal["unet", "resunet"]
MODELS: dict[ModelType, type[torch.nn.Module]] = {
    "unet": UNet,
    "resunet": ResidualUNet,
}
