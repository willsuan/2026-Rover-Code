"""Extract only the past and inject matched, measurable sensor errors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_dynamics.episodes import HISTORY, BLOCK, inventory, load_chunk
from rover_dynamics.observations import History, block_commands, check, PAST

PRIMARY = ("healthy", "bias", "encoder", "late", "frozen")
SHIFT = ("small_bias", "short_delay", "yaw_only", "reversed")
KINDS = PRIMARY + SHIFT
TIMES = np.arange(BLOCK, HISTORY + 1, BLOCK)


@dataclass(frozen=True)
class Past:
    actions: np.ndarray
    rates: np.ndarray  # previous 2 s at 20 ms spacing, including initial sample
    fingerprint: str
    partition: str
    seed: int

    def validate(self):
        n = len(self.actions)
        if not n:
            raise ValueError("missing signal histories")
        check("requests", self.actions, (n, PAST, 2), 1.200001)
        check("wheel", self.rates[:, :, :6], (n, HISTORY + 1, 6), 20.0)
        check("yaw", self.rates[:, :, 6:], (n, HISTORY + 1, 1), 8.0)

    def take(self, idx):
        return Past(
            self.actions[idx],
            self.rates[idx],
            self.fingerprint,
            self.partition,
            self.seed,
        )


def load(root, split):
    folder = Path(root) / split
    spec, entries, identity = inventory(folder, split)
    n = spec["episodes"]
    commands = np.empty((n, PAST, 2), np.float32)
    rates = np.empty((n, HISTORY + 1, 7), np.float32)
    for entry in entries:
        chunk = load_chunk(folder, entry)
        i = entry["offset"]
        rows = slice(i, i + entry["count"])
        commands[rows] = block_commands(chunk["commands"][:, :HISTORY])
        rates[rows, :, :6] = chunk["rates"][:, : HISTORY + 1]
        rates[rows, :, 6] = chunk["twist"][:, : HISTORY + 1, 2]
    out = Past(commands, rates, identity, split, spec["seed"])
    out.validate()
    return out


@dataclass(frozen=True)
class Perturbations:
    noise: np.ndarray
    wheel: np.ndarray
    offset: np.ndarray
    bias: np.ndarray
    freeze: np.ndarray

    @classmethod
    def draw(cls, n, seed):
        if (
            type(n) is not int
            or n < 1
            or type(seed) is not int
            or not 0 <= seed < 2**32
        ):
            raise ValueError("sample count or seed")
        rng = np.random.default_rng(seed)
        white = rng.standard_normal((n, PAST, 7), dtype=np.float32)
        white[:, :, :6] *= 0.04
        white[:, :, 6] *= 0.01
        offset = rng.standard_normal((n, 1, 7), dtype=np.float32)
        offset[:, :, :6] *= 0.012
        offset[:, :, 6] *= 0.003

        def signed(lo, hi):
            return (rng.uniform(lo, hi, size=n) * rng.choice([-1, 1], size=n)).astype(
                "f4"
            )

        return cls(
            white + offset,
            rng.integers(6, size=n),
            signed(2, 4),
            signed(0.05, 0.12),
            rng.integers(PAST // 2, PAST, size=n),
        )


def observe(past: Past, draw: Perturbations, kind):
    """Assign a single intervention to each drive, then add nominal noise.

    For all observations the final lookup is no later than the history
    boundary. In particular no end-of-forecast measurements are available.
    """
    n = len(past.actions)
    if isinstance(kind, str):
        kind = np.full(n, KINDS.index(kind), np.int64)
    if (
        kind.shape != (n,)
        or kind.dtype.kind not in "ui"
        or kind.min() < 0
        or kind.max() >= len(KINDS)
        or draw.noise.shape != (n, PAST, 7)
    ):
        raise ValueError("fault assignment")

    def is_case(label):
        return kind == KINDS.index(label)

    idx = np.arange(n)
    ticks = np.broadcast_to(TIMES, (n, PAST)).copy()
    ticks[is_case("late")] -= BLOCK
    ticks[is_case("short_delay")] -= 2
    frozen = is_case("frozen")
    ticks[frozen] = np.minimum(ticks[frozen], BLOCK * draw.freeze[frozen, None])
    values = past.rates[idx[:, None], ticks]
    yaw = is_case("yaw_only")
    values[yaw, :, 6] = past.rates[yaw][:, TIMES - BLOCK, 6]
    large = is_case("bias")
    values[large, :, 6] += draw.bias[large, None]
    small = is_case("small_bias")
    values[small, :, 6] += 0.03 * np.sign(draw.bias[small, None])
    wheel = is_case("encoder")
    values[idx[wheel], :, draw.wheel[wheel]] += draw.offset[wheel, None]
    reverse = is_case("reversed")
    values[idx[reverse], :, draw.wheel[reverse]] *= -1
    values += draw.noise
    result = History(past.actions, values[:, :, :6], values[:, :, 6])
    result.validate()
    return result


def epoch(n, cycle, seed):
    """Each complete cycle covers every primary label exactly once per drive."""
    step, phase = divmod(cycle, len(PRIMARY))
    stream = np.random.default_rng(np.random.SeedSequence([seed, step]))
    groups = stream.integers(0, len(PRIMARY), size=n)
    noise_seed = int(np.random.SeedSequence([seed, cycle, 711]).generate_state(1)[0])
    return (groups + phase) % len(PRIMARY), noise_seed
