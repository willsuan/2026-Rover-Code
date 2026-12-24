"""Numerical evidence and bounded causal updates shared by training and replay."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from keyframe_motion import design as K, profile
from . import observed as O

LEARNED = ("instant", "memory", "residual", "stacked", "hold", "coarse")
GRID = (0.0, 0.1, 0.35, 1.0)
TREND = (0.0, 0.75)
LIMIT = 0.002
HORIZON = 0.16
WIDTH = K.WIDTH + len(O.CONTEXT) + 2 * len(O.LOCAL) + 2 + 4 + 5
# The frozen filter and learned residual are different experts.
STACK_LIMIT = K.LIMIT


@dataclass(frozen=True)
class Recipe:
    name: str
    long: float = 0.0
    drift: float = 0.0

    def __post_init__(self):
        if (
            self.name not in ("direct", "checked", *LEARNED)
            or type(self.long) is not float
            or self.long not in GRID
            or type(self.drift) is not float
            or self.drift not in TREND
            or (self.name in LEARNED and (self.long or self.drift))
        ):
            raise ValueError("unknown precision filter")

    @property
    def key(self):
        return (
            self.name if self.learned else f"{self.name}_{self.long:g}_{self.drift:g}"
        )

    @property
    def learned(self):
        return self.name in LEARNED

    @property
    def memory(self):
        return self.learned and self.name != "instant"

    @property
    def residual(self):
        return self.name in ("residual", "stacked", "hold", "coarse")

    @property
    def stacked(self):
        return self.name == "stacked"

    @property
    def fine(self):
        return self.name != "coarse"


def rules():
    for name in ("direct", "checked"):
        for gain in GRID:
            for drift in TREND:
                yield Recipe(name, gain, drift)


@dataclass(frozen=True)
class Signal:
    vector: np.ndarray
    anchor: np.ndarray
    delta: np.ndarray
    valid: np.ndarray
    strong: np.ndarray
    checked: np.ndarray
    recent: np.ndarray
    yaw: np.ndarray
    earlier: np.ndarray
    bias: np.ndarray


def evidence(raw, plane, detail, refined, loop, yaw, mass, shift):
    # Remove unsupported features before computing any normalization.
    useful = np.where(refined[..., None], detail, 0.0)
    delta = K.rotate(shift, -yaw)
    vector = np.concatenate(
        [raw, plane, useful.reshape(*raw.shape[:-1], -1), refined, loop, mass, delta],
        axis=-1,
    )
    if vector.shape != (*raw.shape[:-1], WIDTH) or not np.isfinite(vector).all():
        raise ValueError("invalid fusion evidence")
    return vector


def reliable(detail):
    f = O.direct.FEATURES

    def column(name):
        return detail[..., f.index(name)]

    return (
        (column("median_error") < 6.0)
        & (column("step_m") < 0.001)
        & (abs(column("vertical")) < 0.015)
        & (column("fraction") > 0.45)
        & (column("major") - column("minor") < np.log(90.0))
    )


def cycle(valid, anchors, fine, yaw):
    n, k, _ = valid.shape
    loop = np.zeros((n, k, 4))
    recent = valid[..., 0] & (anchors[..., 0] == np.arange(k))
    for j in range(K.LAG - 1, k):
        part = slice(j - K.LAG + 1, j + 1)
        ok = valid[:, j, 1] & recent[:, part].all(1)
        err = fine[:, part, 0].sum(1) - fine[:, j, 1]
        loop[:, j] = K.closed(err, yaw[:, j], ok)
    return loop


def prepare(x, recipe):
    """Select an experiment's input columns. Absolute pose enters only integration."""
    z = K.prepare(x, K.Recipe("dense_bias", "dense"))
    n, t = z.yaw.shape
    if recipe.fine:
        mask = x["refined"][:, 1::2]
        detail = x["refinement"][:, 1::2]
        plane = x["plane"][:, 1::2]
        fine = x["fine"][:, 1::2]
        if (mask & ~z.valid).any() or fine[~mask].any():
            raise ValueError("refinement without a measurement")
        loop = cycle(mask, z.anchor, fine, z.yaw)
    else:
        mask = np.zeros_like(z.valid)
        detail = np.zeros((n, t, 2, len(O.LOCAL)))
        plane = np.zeros((n, t, len(O.CONTEXT)))
        fine = np.zeros_like(z.delta)
        loop = np.zeros((n, t, 4))
    if recipe.stacked:
        _, mass, shift = profile.load().reader.evaluate(x, z)
    else:
        mass = np.zeros((n, t, 3))
        shift = np.zeros((n, t, 2))
    vector = evidence(z.vector, plane, detail, mask, loop, z.yaw, mass, shift)
    delta = np.concatenate([z.delta, fine], axis=-2)
    valid = np.concatenate([z.valid, mask], axis=-1)
    recent = z.valid[..., 0] & (z.anchor[..., 0] == np.arange(t))
    return Signal(
        vector,
        z.anchor,
        delta,
        valid,
        z.strong,
        mask & reliable(detail),
        recent,
        z.yaw,
        mass,
        shift,
    )


@dataclass(frozen=True)
class Gates:
    weights: np.ndarray
    residual: np.ndarray
    prediction: np.ndarray


def trend(x, tau, gain):
    delta = x.delta[..., 0, :] + tau[..., None] * (
        x.delta[..., 2, :] - x.delta[..., 0, :]
    )
    length = np.linalg.norm(delta, axis=-1)
    return delta * (gain * x.recent * HORIZON / np.maximum(length, HORIZON))[..., None]


def conventional(recipe, x):
    if recipe.learned:
        raise ValueError("fixed rule required")
    # A weak broad estimate cannot justify a direct correction by itself.
    fine = x.checked if recipe.name == "checked" else x.valid[..., 2:]
    a, b = x.strong[..., 0], x.strong[..., 1]
    longer = np.where(a, recipe.long, 1.0) * b
    base = np.stack([a * (1.0 - longer), longer], axis=-1)
    weights = np.concatenate(
        [(1.0 - base.sum(-1, keepdims=True)), base * ~fine, base * fine], axis=-1
    )
    pred = trend(x, fine[..., 0].astype(float), recipe.drift * a)
    return Gates(weights, np.zeros_like(pred), pred)


def integrate(prior, x, gates):
    """Vectorized over trajectories. Past offsets stay fixed through later corrections."""
    n, length, _ = prior.shape
    m = gates.weights
    steps = length // 2
    if (
        m.shape != (n, steps, 5)
        or (m[..., 1:][~x.valid]).any()
        or (m < 0).any()
        or not np.allclose(m.sum(-1), 1.0, rtol=0.0, atol=1.0e-10)
    ):
        raise ValueError("unavailable or invalid proposal")
    if (
        np.linalg.norm(gates.residual, axis=-1)
        > STACK_LIMIT * (1.0 - m[..., 0]) + 1.0e-12
    ).any() or (
        np.linalg.norm(gates.prediction, axis=-1) > HORIZON * x.recent + 1.0e-12
    ).any():
        raise ValueError("excessive change to motion")
    h = np.zeros((n, steps + 1, 2))
    out = prior.copy()
    batch = np.arange(n)[:, None]
    for j in range(steps):
        prev = h[:, j]
        impulse = gates.prediction[:, j - 1] if j else np.zeros_like(prev)
        out[:, 2 * j, :2] += prev + 0.5 * impulse
        idx = x.anchor[:, j]
        if (idx < 0).any() or (idx > j).any():
            raise ValueError("future precision constraint")
        starts = h[batch, idx]
        candidates = np.concatenate([starts, starts], axis=1) + x.delta[:, j]
        h[:, j + 1] = (
            m[:, j, :1] * (prev + impulse)
            + (m[:, j, 1:, None] * candidates).sum(1)
            + gates.residual[:, j]
        )
        out[:, 2 * j + 1, :2] += h[:, j + 1]
    if length % 2:
        out[:, -1, :2] += h[:, -1] + (0.5 * gates.prediction[:, -1] if steps else 0.0)
    if not np.isfinite(out).all():
        raise ValueError("invalid integrated trajectory")
    return out
