"""Retrospective, same-support depth estimates for a requested camera."""

TRAIN = (4303, 4317, 4331, 4339)
DEV = (4349, 4357)
TEST = (4373, 4391, 4397, 4409, 4421)
LIMIT = 16_384
COUNT = 64
CANDIDATES = (
    "coarse",
    "nearest",
    "median",
    "strongest",
    "weighted",
    "guarded",
    "single_guarded",
    "front",
    "quantile",
    "robust",
    "local_guarded",
    "local_front",
)
CONTEXT = (
    "frames",
    "near_fraction",
    "front_fraction",
    "winning_time",
    "winning_weight",
    "p10",
    "p90",
    "mode",
    "close_support",
    "residual",
    "mean_weight",
    "weight_spread",
    "front_edge",
    "guarded_edge",
)
MODELS = ("global", "learned")
METHODS = CANDIDATES + MODELS
