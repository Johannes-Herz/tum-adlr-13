from typing import Literal

import torch

from tactex.rl.actions import (
    AbsoluteAngleActionMapper,
    ActionMapper,
    DirectionVectorActionMapper,
    RelativeAngleActionMapper,
)
from tactex.rl.cnn import CNN
from tactex.rl.policy import (
    RandomPolicy,
    RandomRadialPolicy,
    TactexPolicy,
    UncertaintyGreedyPolicy,
    UniformRadialPolicy,
    VanDerCorputRadialPolicy,
)
from tactex.rl.rewards import (
    IoURewardFunction,
    MSERewardFunction,
    RewardFunction,
    StepRewardFunction,
)

type ActionType = Literal["absolute.angle", "relative.angle", "direction.vector"]
ACTION_MAPPERS: dict[ActionType, type[ActionMapper]] = {
    "absolute.angle": AbsoluteAngleActionMapper,
    "relative.angle": RelativeAngleActionMapper,
    "direction.vector": DirectionVectorActionMapper,
}

type RewardType = Literal["mse", "iou", "step"]
REWARD_FUNCTIONS: dict[RewardType, type[RewardFunction]] = {
    "mse": MSERewardFunction,
    "iou": IoURewardFunction,
    "step": StepRewardFunction,
}

type PolicyType = Literal[
    "random",
    "radial.random",
    "radial.uniform",
    "radial.vandercorput",
    "uncertainty.greedy",
    "sb3",
]
POLICIES: dict[PolicyType, type[TactexPolicy]] = {
    "random": RandomPolicy,
    "radial.random": RandomRadialPolicy,
    "radial.uniform": UniformRadialPolicy,
    "radial.vandercorput": VanDerCorputRadialPolicy,
    "uncertainty.greedy": UncertaintyGreedyPolicy,
}

type SB3FeatureExtractorType = Literal["cnn"]
POLICY_MODELS: dict[SB3FeatureExtractorType, type[torch.nn.Module]] = {
    "cnn": CNN,
}

type AlgorithmType = Literal["ppo", "sac"]
