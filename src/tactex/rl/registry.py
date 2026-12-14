from typing import Literal

import torch
from stable_baselines3 import PPO, SAC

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
    NearContactPenalty,
    RepeatRayPenalty,
    RewardFunction,
    StepRewardFunction,
)

type ActionType = Literal["absolute.angle", "relative.angle", "direction.vector"]
ACTION_MAPPERS: dict[ActionType, type[ActionMapper]] = {
    "absolute.angle": AbsoluteAngleActionMapper,
    "relative.angle": RelativeAngleActionMapper,
    "direction.vector": DirectionVectorActionMapper,
}

type RewardType = Literal["mse", "iou", "step", "near-contact", "repeat-ray"]
REWARD_FUNCTIONS: dict[RewardType, type[RewardFunction]] = {
    "mse": MSERewardFunction,
    "iou": IoURewardFunction,
    "step": StepRewardFunction,
    "near-contact": NearContactPenalty,
    "repeat-ray": RepeatRayPenalty,
}

type PolicyType = Literal[
    "random",
    "radial.random",
    "radial.uniform",
    "radial.vandercorput",
    "uncertainty.greedy",
]
POLICIES: dict[PolicyType, type[TactexPolicy]] = {
    "random": RandomPolicy,
    "radial.random": RandomRadialPolicy,
    "radial.uniform": UniformRadialPolicy,
    "radial.vandercorput": VanDerCorputRadialPolicy,
    "uncertainty.greedy": UncertaintyGreedyPolicy,
}

type SB3FeatureExtractorType = Literal["cnn"]
SB3_FEATURE_EXTRACTORS: dict[SB3FeatureExtractorType, type[torch.nn.Module]] = {
    "cnn": CNN,
}

type AlgorithmType = Literal["sb3.ppo", "sb3.sac", "custom.ppo"]  # "custom.sac"
SB3_ALGORITHMS: dict[AlgorithmType, type] = {
    "sb3.ppo": PPO,
    "sb3.sac": SAC,
}
