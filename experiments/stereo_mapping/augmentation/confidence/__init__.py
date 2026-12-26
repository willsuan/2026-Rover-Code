"""Calibrate measured geometric support across time without changing any pose or depth."""

TRAIN = (401, 409, 419, 421, 431)
DEV = (433, 439)
TEST = (443, 449, 457, 461, 463, 467)
STARTS = (0, 17, 34, 51, 68)
ARMS = ("frozen", "platt", "local", "temporal")
RETAIN = 0.25
