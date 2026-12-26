"""Estimate trust for a particular ray and support disk, after rasterization."""

TRAIN = (4011, 4027, 4051, 4073)
DEV = (4091, 4099)
TEST = (4111, 4127, 4139, 4153, 4177)
LIMIT = 12_288
METHODS = ("prior", "penalty", "retrained", "view")
FEATURES = (
    "prior_logit",
    "vote",
    "confidence",
    "agreement",
    "parallax",
    "source_edge",
    "query_disparity",
    "log_radius_px",
    "radial_fraction",
    "incidence",
    "peak_incidence_loss",
    "support3",
    "support9",
    "prior5",
    "median_gap",
    "closer1",
    "farther1",
    "closer4",
    "farther4",
)
