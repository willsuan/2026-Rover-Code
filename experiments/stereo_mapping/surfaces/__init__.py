"""Displaced-view checks on completed procedural stereo reconstructions."""

TRAIN = (307, 311, 313, 317)
DEV = (331, 337)
TEST = (347, 349, 353, 359, 367)
COUNT = 48
SAMPLES = 16_384
QUERIES = (3, 11, 19, 27, 35, 43)
RETAIN = 0.70
CUTOFF = 0.95
FEATURES = (
    "confidence",
    "log_radius",
    "lifetime",
    "visible",
    "measured",
    "agreement",
    "contradiction",
    "occluded",
    "support_weight",
    "contradiction_weight",
    "absolute_depth_gap",
    "signed_depth_gap",
    "appearance_gap",
    "incidence",
    "peak_incidence",
    "support_span",
    "parallax",
    "edge",
    "vote",
)
