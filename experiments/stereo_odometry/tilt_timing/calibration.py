"""Fit one fixed camera pitch and cross-validate causal tilt estimates by section."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from math import radians
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import attitude, audit
from ..exposure_transfer import capture
from ..sky import observations, study as sky
from ..trails import record, timing
from . import clocks, observer

SCALE = 0.9944908845210132
LENGTHS = (10, 25, 50)


def models(lag_ms, pitch_rad):
    return {
        "steady": observer.Options(),
        "clock": observer.Options(lag_ms),
        "constant": observer.Options(0, pitch_rad),
        "both": observer.Options(lag_ms, pitch_rad),
        "short": observer.Options(horizon_s=10),
        "history": observer.Options(horizon_s=30),
        "long": observer.Options(horizon_s=60),
        "history_clock": observer.Options(lag_ms, 0.0, 30),
        "history_constant": observer.Options(0, pitch_rad, 30),
        "history_both": observer.Options(lag_ms, pitch_rad, 30),
    }


@dataclass(frozen=True)
class Episode:
    start: int
    stamps: tuple
    initial: np.ndarray
    turns: tuple
    packets: tuple

    @classmethod
    def begin(cls, part, launch):
        if part.start == 0:
            start = 0
            initial = launch
        else:
            if len(part.readings) < 6:
                return None
            subset = part.readings[:6]
            stamps = np.array([x.time_us for x in subset])
            start = int(np.searchsorted(part.stamps, stamps[-1]))
            vectors = np.array([x.camera_vector for x in subset])
            direction, _ = observer.robust_mean(part.transport(stamps, vectors))
            current = part.rotations[start].T @ direction
            initial = attitude.exp(observer.minimal(current, observer.estimator.DOWN))
        if start + 1 >= len(part.stamps):
            return None
        ticks = tuple(map(int, part.stamps[start:]))
        turns = part.increments[start:].copy()
        turns[:, :3, 3] *= SCALE
        packets = [[] for _ in turns]
        for event in part.readings:
            if event.time_us <= ticks[0]:
                continue
            i = np.searchsorted(ticks, event.time_us)
            packets[i - 1].append(event)
        return cls(
            part.start + start,
            ticks,
            initial,
            tuple(turns),
            tuple(tuple(x) for x in packets),
        )


@dataclass(frozen=True)
class Estimate:
    height: np.ndarray
    sensitivity: np.ndarray
    diagnostics: dict


def forecast(episode, options):
    reader = observer.Reader(episode.stamps[0], episode.initial, options)
    axes = episode.initial
    z = [0.0]
    dz = [0.0]
    previous = False
    for stamp, delta, packet in zip(
        episode.stamps[1:], episode.turns, episode.packets, strict=True
    ):
        step = reader.step(stamp, delta, packet)
        t = delta[:3, 3]
        if not np.array_equal(step[:3, 3], t):
            raise ValueError("tilt revised translation")
        z.append(z[-1] + axes[2] @ t)
        # The offset of the preceding attitude affects this displacement.
        gradient = axes[2, 2] * t[1] - axes[2, 1] * t[2]
        dz.append(dz[-1] + (gradient if previous else 0.0))
        last = reader.reference.age["tilt"]
        previous = last is not None and stamp - last <= observer.FRESH_US
        axes = axes @ step[:3, :3]
    return Estimate(np.asarray(z), np.asarray(dz), reader.diagnostics())


@dataclass(frozen=True)
class Legs:
    start: np.ndarray
    end: np.ndarray
    truth: np.ndarray

    def errors(self, estimated):
        height = estimated.height
        jac = estimated.sensitivity
        return np.stack(
            (
                height[self.end] - height[self.start] - self.truth,
                jac[self.end] - jac[self.start],
            ),
            axis=1,
        )


def segments(episode, gps):
    observed = gps[episode.start : episode.start + len(episode.stamps)]
    if observed.shape != (len(episode.stamps), 3) or not np.isfinite(observed).all():
        raise ValueError("unmatched height reference")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(observed, axis=0), axis=1))]
    results = {}
    for length in LENGTHS:
        end = np.searchsorted(arc, arc + length)
        i = np.flatnonzero(end < len(arc))
        if len(i):
            j = end[i]
            results[length] = Legs(i, j, observed[j, 2] - observed[i, 2])
    return results


def residuals(records, options):
    terms = {length: [] for length in LENGTHS}
    diagnostics = []
    for episode, legs in records:
        if not legs:
            continue
        estimate = forecast(episode, options)
        diagnostics.append(estimate.diagnostics)
        for length, indices in legs.items():
            terms[length].append(indices.errors(estimate))
    if not all(terms.values()):
        raise ValueError("missing development length")
    return {m: np.concatenate(v, axis=0) for m, v in terms.items()}, diagnostics


def unit(length):
    return 0.03 + 0.004 * length


def pitch(values, sections):
    if (
        not sections
        or len(set(sections)) != len(sections)
        or not set(sections).issubset(clocks.TRAIN)
    ):
        raise ValueError("invalid training sections")
    angle = 0.0
    for _ in range(10):
        gradient, information = 0.0, 0.0
        for n in sections:
            for m in LENGTHS:
                a, b = (values[n][m] / unit(m)).T
                weight = 1.0 / np.sqrt(1.0 + (a + b * angle) ** 2)
                gradient += float(np.mean(a * b * weight))
                information += float(np.mean(b * b * weight))
        penalty = len(sections) * len(LENGTHS) * 0.05 / radians(1.0) ** 2
        angle = float(
            np.clip(-gradient / (information + penalty), -radians(2), radians(2))
        )
    return angle


def metrics(residual):
    stats = {}
    for length, errors in residual.items():
        v = errors[:, 0]
        row = audit.stats(np.abs(v))
        stats[str(length)] = dict(**row, signed_median_m=float(np.median(v)))
    loss = np.mean(
        [[stats[str(m)][k] / unit(m) for k in ("median", "p95")] for m in LENGTHS]
    )
    return dict(legs=stats, loss=float(loss))


def select(windows):
    names = tuple(models(0, 0.0))
    if set(windows) != set(map(str, clocks.TRAIN)) or any(
        set(d) != set(names) for d in windows.values()
    ):
        raise ValueError("incomplete validation")
    losses = {k: [windows[str(n)][k]["loss"] for n in clocks.TRAIN] for k in names}
    if any(not np.isfinite(x) or x < 0.0 for row in losses.values() for x in row):
        raise ValueError("invalid vertical loss")
    costs = {k: float(np.mean(row)) for k, row in losses.items()}
    best = min(names[1:], key=costs.__getitem__)
    wins = sum(a < b for a, b in zip(losses[best], losses["steady"], strict=True))
    return dict(
        primary=best,
        costs=costs,
        wins=wins,
        qualified=wins >= 2 and costs[best] <= 0.95 * costs["steady"],
    )


def sources():
    return dict(
        program=digest(Path(__file__).read_bytes()),
        clock=digest(Path(clocks.__file__).read_bytes()),
        gravity=digest(Path(observer.__file__).read_bytes()),
        sky=sky.sources(),
    )


def train(root, prior, folder, clock, *, verify=False):
    histories, scan, key = clocks.calibrate(root, prior, folder, verify=True)
    if clock != key:
        raise ValueError("unknown timing scan")
    records, baselines, inputs = {}, {}, {}
    for n, parts in histories.items():
        launch = observations.launch(root, record.route(n).first)
        episodes = [ep for p in parts if (ep := Episode.begin(p, launch)) is not None]
        attitude_ref, gps = record.route(n).reference(root)
        if not np.allclose(attitude_ref, launch, atol=1e-12, rtol=0):
            raise ValueError("different launch attitude")
        records[n] = [(ep, segments(ep, gps)) for ep in episodes]
        inputs[str(n)] = dict(
            initial=digest(canonical(launch.tolist())),
            episodes=len(episodes),
            scored=sum(bool(legs) for _, legs in records[n]),
            windows={
                str(m): sum(len(d[m].start) for _, d in records[n] if m in d)
                for m in LENGTHS
            },
        )
        baselines[n] = residuals(records[n], observer.Options())[0]
    folds, validation, usage = {}, {}, {}
    for n in clocks.TRAIN:
        fit = tuple(k for k in clocks.TRAIN if k != n)
        lag = clocks.choose(scan["values"], fit)["lag_ms"]
        beta = pitch(baselines, fit)
        folds[str(n)] = dict(lag_ms=lag, pitch_rad=beta)
        trials, counts = {}, {}
        for name, options in models(lag, beta).items():
            values, diagnostics = residuals(records[n], options)
            trials[name] = metrics(values)
            counts[name] = diagnostics
        validation[str(n)] = trials
        usage[str(n)] = counts
        print(
            n,
            lag,
            np.rad2deg(beta),
            {k: round(v["loss"], 5) for k, v in trials.items()},
            flush=True,
        )
    selection = select(validation)
    lag = scan["fitted"]["lag_ms"]
    beta = pitch(baselines, clocks.TRAIN)
    final = {k: asdict(v) for k, v in models(lag, beta).items()}
    print(selection, "lag", lag, "pitch", np.rad2deg(beta))
    return capture.write(
        folder / "calibration.json",
        dict(
            format="gravity-calibration-1",
            clock=clock,
            inputs=inputs,
            code=sources(),
            scale=SCALE,
            folds=folds,
            validation=validation,
            usage=usage,
            selection=selection,
            models=final,
        ),
        verify,
    )


def frozen(folder, expected):
    raw = (folder / "calibration.json").read_bytes()
    fit = parse(raw)
    scan = clocks.frozen(folder, fit["clock"])
    choices = models(scan["fitted"]["lag_ms"], fit["models"]["constant"]["pitch_rad"])
    if (
        not expected
        or expected != digest(raw)
        or canonical(fit) != raw
        or fit["format"] != "gravity-calibration-1"
        or fit["code"] != sources()
        or fit["scale"] != SCALE
        or fit["selection"] != select(fit["validation"])
        or fit["models"] != {k: asdict(v) for k, v in choices.items()}
    ):
        raise ValueError("unknown calibration")
    return fit, choices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--clock", required=True)
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    print(train(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
