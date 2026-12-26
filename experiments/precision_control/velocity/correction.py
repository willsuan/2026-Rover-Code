"""A fixed-lag update to two completed velocities, never to an earlier control input."""

from __future__ import annotations

import numpy as np
from precision_motion import fusion
from rover_replay.records import natural

METHODS = ("weighted", "direct")
BOUND_M = 0.060
WIDTH = 12
LAST_INDEX = 70
WINDOWS = LAST_INDEX // 2
STATUS = dict(
    M="missing",
    N="no_anchor",
    S="stale",
    I="invalid",
    W="weak",
    A="accepted",
    C="capped",
    H="held",
    D="declined",
)
USED = "AC"


def observe(reading, obs, detail):
    """Only the near edge is a candidate. The current pose is never differenced."""
    if reading.index != obs.index or obs.index % 2:
        raise ValueError("expected a completed stereo opportunity")
    near = obs.edges
    refined = detail.refined[0]
    trusted = refined and fusion.reliable(detail.refinement[0])
    return np.array(
        [
            near.anchor[0],
            obs.delivered,
            near.valid[0],
            near.strong[0],
            refined,
            trusted,
            reading.weights[1],
            reading.weights[3],
            *near.delta[0],
            *detail.fine[0],
        ],
        float,
    )


def choose(method, index, edge):
    """Return a status code and displacement residual in the launch frame, in metres."""
    if (
        method not in METHODS
        or natural(index, 2, LAST_INDEX) % 2
        or type(edge) is not np.ndarray
        or edge.shape != (WIDTH,)
        or edge.dtype != np.float64
        or not np.isfinite(edge).all()
    ):
        raise ValueError("invalid velocity observation")
    anchor, delivered, valid, strong, fine, trusted, wc, wf = edge[:8]
    coarse = edge[8:10]
    refined = edge[10:]
    if (
        not ((edge[1:6] == 0) | (edge[1:6] == 1)).all()
        or (
            anchor != -1
            and not (
                0 <= anchor < index
                and anchor % 2 == 0
                and index - anchor <= 12
                and delivered
            )
        )
        or (anchor < 0 and valid)
        or (not valid and (strong or fine or wc or coarse.any()))
        or (not fine and (trusted or wf or refined.any()))
        or min(wc, wf) < 0
        or wc + wf > 1 + 1e-10
        or abs(edge[8:]).max() > 2.6
    ):
        raise ValueError("inconsistent near-edge evidence")
    zero = np.zeros(2)
    if not delivered:
        return "M", zero
    if anchor == -1:
        return "N", zero
    if anchor != index - 2:
        return "S", zero
    if not valid:
        return "I", zero
    if not (trusted or strong):
        return "W", zero
    if method == "direct":
        delta = refined.copy() if trusted else coarse.copy()
    else:
        if not (wc * strong + wf * trusted):
            return "W", zero
        delta = wc * strong * coarse + wf * trusted * refined
    length = float(np.linalg.norm(delta))
    if length > BOUND_M:
        return "C", delta * (BOUND_M / length)
    return "A", delta


def distribute(prior, yaw, delta):
    """Minimum squared adjustment for a fixed pair displacement and midpoint headings."""
    if (
        prior.shape != (2, 3)
        or prior.dtype != np.float32
        or yaw.shape != (3,)
        or delta.shape != (2,)
        or not all(np.isfinite(v).all() for v in (prior, yaw, delta))
        or np.linalg.norm(delta) > BOUND_M + 1e-12
        or not np.allclose(
            np.diff(yaw), prior[:, 2].astype(float) * 0.1, atol=1e-10, rtol=0
        )
    ):
        raise ValueError("inconsistent completed intervals")
    mid = (yaw[:-1] + yaw[1:]) * 0.5
    c, s = np.cos(mid), np.sin(mid)
    x, y = delta / 0.2
    answer = prior.copy()
    answer[:, :2] += np.column_stack((c * x + s * y, c * y - s * x))
    return answer


def recency(codes):
    """Age in 100 ms blocks of the latest corrected pair still in the 2 s history.

    Negative means none in the response window, or no decision. Aged samples
    keep their original slots. No measurement is copied into a later pair.
    """
    if len(codes) != WINDOWS or any(k not in STATUS for k in codes):
        raise ValueError("invalid support timeline")
    ages = np.full(WINDOWS + 1, -1, "i1")
    last = None
    for i, code in enumerate(codes, 1):
        if code in "HD":
            if (code == "D" and i != 1) or set(codes[i - 1 :]) != {code}:
                raise ValueError("correction after inhibition")
            break
        if code in USED:
            last = i
        if last is not None and i - last < 10:
            ages[i] = 2 * (i - last)
    return ages
