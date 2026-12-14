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
    EmptyRayPenalty,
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

type RewardType = Literal[
    "iou", "mse", "empty_ray", "step", "repeat_ray", "near_contact"
]
REWARD_FUNCTIONS: dict[RewardType, type[RewardFunction]] = {
    "iou": IoURewardFunction,
    "mse": MSERewardFunction,
    "empty_ray": EmptyRayPenalty,
    "step": StepRewardFunction,
    "repeat_ray": RepeatRayPenalty,
    "near_contact": NearContactPenalty,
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
