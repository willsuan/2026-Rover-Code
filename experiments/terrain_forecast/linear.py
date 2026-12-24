"""Matched linear corrections for domain shift and stereo evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rover_dynamics.motion import body_increments, integrate


def design(x, vision):
    # Kinematic terms are identical across terrain siblings. Only features
    # from measured disparity can distinguish their futures.
    t = np.arange(1, 21)[None, :, None] / 20
    pos = x.baseline
    motion = np.concatenate(
        (
            x.dynamics,
            pos,
            pos**2,
            x.dynamics[:, :, 2:5] ** 2,
            np.broadcast_to(t, pos[:, :, :1].shape),
            np.ones_like(pos[:, :, :1]),
        ),
        axis=2,
    )
    channels = [motion]
    if vision:
        weight = np.minimum(1, 2 * x.sensors[..., 1])
        height = np.clip((x.sensors[..., 0] - 0.009) * 12, 0.0, 2.0) * weight
        stripe = height.mean(axis=-1)
        peak = stripe.max(-1)
        channels.extend((stripe.reshape(*pos.shape[:2], -1), peak, peak**2))
    frame = np.concatenate(channels, axis=-1)

    def history(lag):
        a = np.zeros_like(frame)
        a[:, lag:] = frame[:, :-lag]
        return a

    return np.concatenate([frame, history(1), history(3), history(6)], axis=2).astype(
        float
    )


def gate(x):
    """No update without measured support along at least one wheel track."""
    seen = (x.sensors[..., 1] > 0).any(axis=(2, 3, 4))
    return np.maximum.accumulate(seen, axis=1)


@dataclass(frozen=True)
class Correction:
    coefficients: np.ndarray
    vision: bool

    @classmethod
    def fit(cls, data, *, vision=True, ridge=0.00015, block=512):
        if (
            data.split != "fit"
            or not 1e-7 <= ridge <= 1
            or type(block) is not int
            or block < 1
            or type(vision) is not bool
        ):
            raise ValueError("calibration split or settings")
        gram = cross = None
        count = 0
        for i in range(0, len(data.path), block):
            s = slice(i, i + block)
            x = data.x.take(s)
            x.validate()
            a = design(x, vision)
            target = body_increments(data.path[s]) - x.dynamics[:, :, 2:5]
            if vision:
                mask = gate(x)
                a = a[mask]
                b = target[mask]
            else:
                a = a.reshape(-1, a.shape[-1])
                b = target.reshape(-1, 3)
            if gram is None:
                gram = np.zeros((a.shape[-1], a.shape[-1]), float)
                cross = np.zeros((a.shape[-1], 3), float)
            gram += np.dot(a.T, a)
            cross += np.dot(a.T, b)
            count += len(a)
        if not count:
            raise ValueError("no supported training measurements")
        beta = np.linalg.solve(gram + ridge * count * np.eye(len(gram)), cross)
        if not np.isfinite(beta).all():
            raise ValueError("invalid terrain fit")
        return cls(beta, vision)

    def predict(self, x):
        x.validate()
        a = design(x, self.vision)
        change = np.einsum("ntp,po->nto", a, self.coefficients)
        if self.vision:
            change *= gate(x)[:, :, None]
        result = integrate(x.dynamics[:, :, 2:5] + change)
        if self.vision:
            result = np.where(gate(x)[:, :, None], result, x.baseline)
        return result
