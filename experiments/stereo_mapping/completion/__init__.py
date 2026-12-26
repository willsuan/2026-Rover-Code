"""Appearance-only completion where inverse-depth transport has no current-left ray."""

METHODS = ("carry", "rotation", "previous", "current", "global", "adaptive")
KINDS = METHODS[-2:]
PRIMARY = 8
CHECKS = (20, 12)
