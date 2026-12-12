from typing import Literal

type ActionType = Literal["absolute.angle", "relative.angle", "direction.vector"]

type RewardType = Literal["mse", "iou"]

type PolicyType = Literal[
    "random",
    "radial.random",
    "radial.uniform",
    "radial.vandercorput",
    "uncertainty.greedy",
    "model",
    "sb3",
]

type ModelPolicyModelType = Literal["cnn"]

type AlgorithmType = Literal["ppo", "sac"]
