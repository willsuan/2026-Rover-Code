"""Physical support for free space before a candidate surface."""

TRAIN = (4513, 4523, 4547, 4561, 4573, 4583)
DEV = (4603, 4613, 4637)
TEST = (4651, 4663, 4673, 4691, 4721, 4751, 4783, 4793)
LIMIT = 12_288
FITTED = ("refit", "frames", "endpoint", "path")
CONTROLS = ("prior", "view", "agreement", "physical")
METHODS = CONTROLS + FITTED
DEPTHS = ("coarse", "robust", "learned", "corrected")
TRACE = (
    "inside",
    "available",
    "support",
    "clear",
    "hidden",
    "absolute",
    "signed",
    "confidence",
    "alignment",
    "smooth",
    "precision",
    "peak",
    "sensitivity",
    "rms",
    "strongest",
    "norm",
    "step",
    "stable",
    "minimum",
    "average",
    "unknown",
    "blocked",
    "crossings",
    "last",
)
COMMON = (
    "view",
    "robust",
    "gap",
    "frame_mass",
    "agreement",
    "support",
    "clear",
    "confidence",
    "alignment",
    "precision",
    "peak",
    "rms",
    "adjustment",
)
EXTRA = {
    "endpoint": ("inside", "available", "hidden", "absolute", "smooth", "sensitivity"),
    "path": TRACE[-6:],
}
FRAMES = (
    "view",
    "robust",
    "gap",
    "frame_mass",
    "agreement",
    "source_count",
    "near_fraction",
    "front_fraction",
    "peak_mass",
    "close_support",
    "residual",
    "front_edge",
    "guarded_edge",
    "median_gap",
    "front_gap",
    "weighted_gap",
    "nearest_gap",
    "single_gap",
    "learned_gap",
)
