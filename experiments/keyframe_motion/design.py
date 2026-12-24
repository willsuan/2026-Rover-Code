"""What the fusion network and constant controls can see, on even slots only."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import edges as E

LAG = E.LONG // E.STRIDE
WIDTH = 2 * E.BODY + 1 + 2 * (E.WIDTH + 3) + 4
LIMIT = 0.004
LEARNED = (
    "short",
    "sparse",
    "dense",
    "instant",
    "short_bias",
    "sparse_bias",
    "dense_bias",
)
GRID = tuple(j / 4 for j in range(5))


@dataclass(frozen=True)
class Recipe:
    kind: str
    mode: str
    gain: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if (
            self.kind not in ("prior", "fixed", "tuned", *LEARNED)
            or self.mode not in E.MODES
            or type(self.gain) is not tuple
            or len(self.gain) != 2
            or any(type(g) is not float or g not in GRID for g in self.gain)
            or (self.kind != "tuned" and any(self.gain))
            or (self.mode == "short" and self.gain[1])
            or (self.kind == "prior" and self.mode != "short")
            or (self.kind in LEARNED and self.mode != schedule(self.kind))
        ):
            raise ValueError("invalid fusion recipe")

    @property
    def memory(self):
        return self.kind in LEARNED and self.kind != "instant"

    @property
    def residual(self):
        return self.kind.endswith("_bias")


def schedule(kind):
    if kind not in LEARNED:
        raise ValueError("unknown trained variant")
    return "dense" if kind == "instant" else kind.removesuffix("_bias")


def controls():
    yield Recipe("prior", "short")
    for mode in E.MODES:
        yield Recipe("fixed", mode)
        for a in GRID:
            for b in GRID:
                if (mode == "short") == (b == 0) and (a or b):
                    yield Recipe("tuned", mode, (a, b))


@dataclass(frozen=True)
class Signal:
    # K rows of even observations. The estimated yaw at each one defines
    # forward and left. Anchors are earlier event numbers, including zero.
    vector: np.ndarray
    present: np.ndarray
    anchor: np.ndarray
    delta: np.ndarray
    valid: np.ndarray
    strong: np.ndarray
    yaw: np.ndarray


def rotate(x, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack(
        [c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]], axis=-1
    )


def features(body, delivered, statistics, present, valid, strong, loop):
    # All inputs share leading axes. No standardization data from other schedules.
    evidence = np.where(present[..., None], statistics, 0.0)
    parts = [
        body,
        delivered[..., None],
        evidence.reshape(*body.shape[:-1], 2 * E.WIDTH),
        present,
        valid,
        strong,
        loop,
    ]
    values = np.concatenate(parts, axis=-1)
    if values.shape[-1] != WIDTH or not np.isfinite(values).all():
        raise ValueError("invalid fusion observations")
    return values


def closed(difference, yaw, complete):
    body = rotate(difference, -yaw)
    return np.concatenate(
        (
            np.where(complete[..., None], body, 0.0),
            np.where(complete, np.linalg.norm(body, axis=-1), 0.0)[..., None],
            complete[..., None],
        ),
        axis=-1,
    )


def prepare(x, recipe):
    """No labels, absolute positions, odd-slot images, historic poses or wheel data."""
    n, length = x["delivered"].shape
    count = length // E.STRIDE
    use = slice(1, 2 * count, 2)
    yaw = x["pose"][:, use, 2]
    original = x["anchor"][:, use]
    enabled = original >= 0
    if recipe.mode == "short":
        enabled[:, :, 1] = False
    elif recipe.mode == "sparse":
        enabled[:, :, 1] &= np.arange(1, count + 1)[None, :] % LAG == 0
    if recipe.kind == "prior":
        enabled[:] = False
    anchor = np.where(enabled, original // E.STRIDE, 0)
    valid = enabled & x["valid"][:, use]
    strong = enabled & x["strong"][:, use]
    delta = np.where(valid[..., None], x["delta"][:, use], 0.0)
    loop = np.zeros((n, count, 4))
    if recipe.memory and recipe.mode != "short":
        # A short match that spans a dropout cannot close the full five-edge cycle.
        ok = valid[:, :, 0] & (anchor[:, :, 0] == np.arange(count))
        for i in range(LAG - 1, count):
            window = slice(i - LAG + 1, i + 1)
            complete = valid[:, i, 1] & ok[:, window].all(1)
            difference = delta[:, window, 0].sum(1) - delta[:, i, 1]
            loop[:, i] = closed(difference, yaw[:, i], complete)
    vector = features(
        x["body"][:, : count * 2].reshape(n, count, 2 * E.BODY),
        x["delivered"][:, use],
        x["statistics"][:, use],
        enabled,
        valid,
        strong,
        loop,
    )
    return Signal(vector, enabled, anchor, delta, valid, strong, yaw)


def normalize(vector, present, center, scale):
    out = np.clip((vector - center) / scale, -6.0, 6.0)
    k = E.BODY * 2 + 1
    q = out[..., k : k + 2 * E.WIDTH].reshape(*present.shape, E.WIDTH)
    q[~present] = 0.0
    return out


def gains(recipe, strong):
    if recipe.kind == "prior":
        return np.broadcast_to([1.0, 0.0, 0.0], (*strong.shape[:-1], 3))
    if recipe.kind not in ("fixed", "tuned"):
        raise ValueError("learned rule needs a network")
    p = (1.0, 1.0) if recipe.kind == "fixed" else recipe.gain
    a, b = strong[..., 0] * p[0], strong[..., 1] * p[1]
    return np.stack(((1 - a) * (1 - b), a * (1 - b), b), axis=-1)


def integrate(x, z, weights, shift):
    """Vectorized over drives. A second implementation in the streaming reader
    uses a small circular history and does not call this function.
    """
    n, length = x["delivered"].shape
    h = np.zeros((n, length // 2 + 1, 2))
    batch = np.arange(n)[:, None]
    for i in range(1, h.shape[1]):
        old = z.anchor[:, i - 1]
        if (old >= i).any() or (old < 0).any():
            raise ValueError("noncausal keyframe")
        w = weights[:, i - 1]
        proposal = h[batch, old] + z.delta[:, i - 1]
        h[:, i] = (
            w[:, :1] * h[:, i - 1]
            + (w[:, 1:, None] * proposal).sum(1)
            + shift[:, i - 1]
        )
    y = x["pose"].copy()
    y[:, :, :2] += h[:, np.arange(1, length + 1) // 2]
    if not np.isfinite(y).all():
        raise ValueError("invalid keyframe trajectory")
    return y
