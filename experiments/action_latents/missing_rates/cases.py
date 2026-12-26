"""Seven alternatives per start. Keep the missing-sensor path isolated."""

from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .. import corpus, portable, assessment, cache
from . import response, replay

YAW = ("gyro_bias", "noise_low", "noise_high", "frozen_yaw")
CAMERA = ("wrong_view", "masked", "blank", "frozen_video")
TEST = ("test", "geometry", "lag_grip", *YAW, *CAMERA)
PANELS = ("dev", "calibration", *TEST)
STATUS = ("reference", "estimated", "unsupported_registration", "outside_limits")
REFERENCES = ("measured", "no_wheels")


def partition(panel):
    if panel not in PANELS:
        raise ValueError("unknown intervention")
    return panel if panel in corpus.COUNTS else "test"


def intervene(batch, panel, first):
    """A copy-free prefix except where an input changes. Labels are never accepted."""
    partition(panel)
    n = len(batch["past"])
    if (
        set(batch) != replay.IMAGES | {"gyro"}
        or not n
        or n != corpus.SHARD
        or type(first) is not int
        or first < 0
        or first % corpus.SHARD
    ):
        raise ValueError("complete pre-decision block required")
    changed = dict(batch)
    rate = batch["gyro"]
    if panel == "gyro_bias":
        changed["gyro"] = rate + np.float32(0.08)
    elif panel in ("noise_low", "noise_high"):
        noise = np.random.default_rng([781625, first]).normal(size=rate.shape)
        scale = 0.003 if panel == "noise_low" else 0.010
        changed["gyro"] = (rate + scale * noise).astype("<f4")
    elif panel == "frozen_yaw":
        changed["gyro"] = rate[:, 0:1].repeat(20, 1)
    elif panel == "frozen_video":
        changed["video"] = batch["video"][:, -1:].repeat(4, 1)
    elif panel == "wrong_view":
        idx = cache.scene_indices(n, panel)
        for k in ("video", "disparity"):
            changed[k] = batch[k][idx]
    elif panel in ("blank", "masked"):
        for k, dim in (("video", 3), ("disparity", 2)):
            x = batch[k].copy()
            w = x.shape[dim]
            a, b = (0, w) if panel == "blank" else (w // 4, 3 * w // 4)
            if k == "video":
                x[:, :, :, a:b] = 0
            else:
                x[:, :, a:b] = 0
            changed[k] = x
    return changed


def one(system, raw, method):
    if method == "measured":
        wanted = replay.IMAGES | {"gyro", "encoder"}
    elif method in replay.GYRO:
        wanted = replay.IMAGES | {"gyro"}
    else:
        wanted = replay.IMAGES
    fields = {k: raw[k] for k in sorted(wanted)}
    tic = perf_counter()
    trial = system.inspect(method, fields, portable.STAMP)
    elapsed = perf_counter() - tic
    record = dict(
        states=trial.review.forecast.state[0],
        scores=trial.review.forecast.probability[0],
        strip=trial.review.strip,
        support=trial.eligible,
        raw_support=trial.review.supported,
        status=STATUS.index(trial.status),
    )
    if method != "measured":
        record["rigid"] = trial.rigid.strip
        record["rigid_support"] = trial.rigid.supported
    if trial.estimate is not None:
        q = trial.estimate
        record.update(rates=q.rates, estimated_offset=q.offset, estimated_noise=q.noise)
    return record, elapsed


def merge(rows):
    if not rows or any(set(v) != set(rows[0]) for v in rows):
        raise ValueError("missing result")
    return {k: np.stack([v[k] for v in rows]) for k in rows[0]}


def diagnose(sensor, model):
    """A separate call after every missing-channel estimate for this start."""
    if set(sensor) != set(portable.FIELDS):
        raise ValueError("expected full-sensor diagnostic")
    return one(model, sensor, "measured")


@dataclass(frozen=True)
class Collection:
    tape: dict
    actual: np.ndarray
    hit: np.ndarray
    measured: np.ndarray
    moving: np.ndarray
    source: str
    panel: str

    def __len__(self):
        return len(self.actual)

    def check(self):
        n = len(self)
        if (
            set(self.tape) != set(replay.METHODS)
            or self.hit.shape != (n, 7)
            or self.hit.dtype != bool
            or self.actual.shape != (n, 7, 4, 5)
            or self.measured.shape != (n, 20, 7)
            or self.moving.shape != (n,)
        ):
            raise ValueError("complete replay required")
        blind = self.tape["no_wheels"]
        for name, data in self.tape.items():
            if any(len(x) != n or not np.isfinite(x).all() for x in data.values()):
                raise ValueError("incomplete result arrays")
            self.prediction(name)
            if name != "measured":
                if not np.array_equal(
                    data["rigid"], blind["strip"]
                ) or not np.array_equal(data["rigid_support"], blind["raw_support"]):
                    raise ValueError("rate leak into rigid veto")
                if np.any(data["support"] & ~blind["raw_support"]):
                    raise ValueError("rigid support restored")
            if (
                np.any(data["support"] & ~data["raw_support"])
                or data["support"][data["status"] > 1].any()
            ):
                raise ValueError("veto lost")
        return self

    def prediction(self, name):
        data = self.tape[name]
        return assessment.Forecast(data["states"], data["scores"]).check(len(self))


def outcomes(batch):
    """Physical targets and original rate history for scoring only."""
    n = len(batch["path"])
    actual = np.concatenate(
        [
            batch["path"][:, :, 4::5],
            batch["slip"][:, :, 4::5, None],
            batch["tilt"].reshape(n, 7, 4, 5).max(-1, keepdims=True),
        ],
        -1,
    )
    return dict(
        actual=actual,
        hit=batch["first_ms"] < 65535,
        measured=response.tangential(batch["gyro"], batch["encoder"]),
    )


def collect(root, system, panel, *, pilot=False):
    if pilot and panel != "dev":
        raise ValueError("development only")
    part = partition(panel)
    src = root / "source"
    cfg, entries, identity = corpus.catalog(src, part)
    if not pilot and cfg != corpus.recipe(part, corpus.COUNTS[part]):
        raise ValueError("incomplete simulation")
    if part == "dev" and system.response.training["source"][part] != identity:
        raise ValueError("wrong development recordings")
    rows = {k: [] for k in replay.METHODS}
    seconds = {k: [] for k in replay.METHODS}
    motion = []
    for e in entries:
        raw = corpus.read(src, part, e, keys=tuple(sorted(replay.IMAGES | {"gyro"})))
        group = intervene(raw, panel, e["first"])
        motion.append(np.any(group["past"] != 0, axis=(1, 2)))
        for i in range(e["count"]):
            sample = {k: t[i] for k, t in group.items()}
            # No encoder, simulator state or target has been decompressed.
            for name in (*replay.VISION, *replay.GYRO):
                trial, delay = one(system, sample, name)
                rows[name].append(trial)
                seconds[name].append(delay)
    # Read the full-sensor reference only after all imputed decisions are immutable.
    for e in entries:
        raw = corpus.read(src, part, e, keys=tuple(sorted(replay.IMAGES | {"gyro"})))
        group = intervene(raw, panel, e["first"])
        group.update(corpus.read(src, part, e, keys=("encoder",)))
        for i in range(e["count"]):
            trial, delay = diagnose({k: t[i] for k, t in group.items()}, system)
            rows["measured"].append(trial)
            seconds["measured"].append(delay)
    labels = [
        outcomes(
            corpus.read(
                src,
                part,
                e,
                keys=("gyro", "encoder", "path", "tilt", "slip", "first_ms"),
            )
        )
        for e in entries
    ]
    joined = {k: np.concatenate([v[k] for v in labels]) for k in labels[0]}
    tape = {k: merge(v) for k, v in rows.items()}
    result = Collection(
        tape, **joined, moving=np.concatenate(motion), source=identity, panel=panel
    )
    return result.check(), {
        k: assessment.stats(np.asarray(t[8:]) * 1000) for k, t in seconds.items()
    }
