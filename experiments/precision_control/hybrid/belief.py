"""Reconstruct the diagnostic lag weights and turn update from measured prefixes.

An offline explanation of the Hybrid estimator. No physical positions, scene
parameters, future requests or force observations enter a forecast.
"""

from __future__ import annotations

import numpy as np
from visual_response import response as R

from . import predict as P


def grid(g, posterior):
    """Use row-major response times and columns of pure delays for the display."""
    delays = np.unique(g.delay)
    response = np.unique(g.tau)
    if len(delays) != 11 or len(response) != 11:
        raise ValueError("different bank size")
    weights = np.zeros((2, len(response), len(delays)))
    weights[:, np.searchsorted(response, g.tau), np.searchsorted(delays, g.delay)] = (
        posterior.weight[0]
    )
    if not np.allclose(weights.sum((1, 2)), 1.0, atol=1e-12, rtol=0):
        raise ValueError("lost delay hypothesis")

    def side(k):
        w = weights[k]
        return dict(
            mean_delay_ms=float(1000 * (w.sum(0) @ delays)),
            mean_response_ms=float(1000 * (w.sum(1) @ response)),
            weight=w.tolist(),
        )

    return dict(
        delay_ms=np.rint(1000 * delays).astype(int).tolist(),
        response_ms=np.rint(1000 * response).astype(int).tolist(),
        left=side(0),
        right=side(1),
    )


def conditioned(posterior, paths, gyro):
    """Rebuild the correction without the stream's internal state."""
    center = []
    cov = []
    for weight, paths_for_side in zip(posterior.weight[0], paths, strict=True):
        mean = weight @ paths_for_side
        deviations = paths_for_side - mean
        cov.append(deviations.T @ (deviations * weight[:, None]))
        center.append(mean)
    mean = float((center[1][-1] + center[0][-1]) * 0.5)
    expected = (center[1] - center[0]) * 0.5
    angular = 0.25 * (cov[0] + cov[1]) + P.NOISE**2 * np.eye(len(gyro))
    cross = 0.25 * (cov[1] - cov[0])[-1]
    gain = np.linalg.solve(angular, cross)
    delta = R.HALF_WIDTH * gyro - expected
    bound = 3 * np.sqrt(np.diag(angular))
    return mean, float(gain @ np.clip(delta, -bound, bound))


def explain(begin, available, commands, native, forecast, reported):
    """Compare each diagnostic reconstruction against the recorded forward speed."""
    anchor = begin - 1
    lo = max(0, anchor - P.PAST)
    eligible = bool(P.available(available[lo:anchor]))
    slots = np.flatnonzero(forecast)
    if (
        (len(slots) and not eligible)
        or len(slots) > P.MAXIMUM
        or not np.array_equal(slots, np.arange(anchor, anchor + len(slots)))
    ):
        raise ValueError("invalid forecast receipt sequence")
    if not len(slots):
        return dict(anchor_ms=100 * anchor, eligible=eligible, grid=None, updates=[])
    old = commands[5 * lo : 5 * anchor].reshape(-1, 5, 2).mean(1)
    h = P.prefix(old, native[lo:anchor])
    g, posterior = R.identify(h)
    initial = R.modes(h.motion[0, -1].astype(float))
    paths = []
    trace = []
    for k, t in enumerate(slots):
        # Only requests issued up to this completed observation are exposed.
        current = (
            commands[5 * anchor : 5 * (t + 1)].reshape(-1, 5, 2).mean(1).astype("f4")
        )
        requests = np.vstack((h.actions[0, -R.PENDING :], current)).astype(float)
        drive = g.drive[:, k, : len(requests)] @ requests
        modes = posterior.gain[0] * drive.T + initial[:, None] * g.carry[:, k]
        paths.append(modes)
        gyro = native[anchor : t + 1, 2].astype(float)
        mean, correction = conditioned(posterior, np.stack(paths, axis=-1), gyro)
        prior = float(native[t, 0])
        new = np.clip(mean + correction, prior - P.LIMIT, prior + P.LIMIT)
        if np.float32(new) != reported[t, 0]:
            raise ValueError("turn correction does not reproduce the recorded speed")
        trace.append(
            dict(
                ms=int((t + 1) * 100),
                request_mps=float(current[-1].astype(float).mean()),
                native_mps=prior,
                identified_mps=mean,
                turn_radps=float(gyro[-1]),
                delta_mps=correction,
                used_mps=float(reported[t, 0]),
                capped=bool(abs(mean + correction - prior) > P.LIMIT),
            )
        )
    return dict(
        anchor_ms=100 * anchor,
        eligible=eligible,
        grid=grid(g, posterior),
        updates=trace,
    )
