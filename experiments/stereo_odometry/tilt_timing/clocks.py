"""Measure gravity agreement under candidate timestamps using camera turns alone."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import aiding, attitude
from ..centres import recording, study as previous
from ..exposure_transfer import capture
from ..path_fit import model
from ..trails import timing

TRAIN = recording.DEVELOPMENT
LAGS = tuple(range(-750, 1251, 25))
DELAYS = (500, 1000, 2000)


@dataclass(frozen=True)
class Segment:
    start: int
    stamps: np.ndarray
    increments: np.ndarray
    readings: tuple
    rotations: np.ndarray
    vectors: np.ndarray

    @classmethod
    def build(cls, start, stamps, increments, readings):
        stamps = np.asarray(stamps, dtype=np.int64)
        if (
            len(stamps) < 2
            or increments.shape != (len(stamps) - 1, 4, 4)
            or np.any(np.diff(stamps) <= 0)
            or np.any(np.diff(stamps) > 3_000_000)
            or not np.isfinite(increments).all()
            or not np.all(increments[:, 3] == [0, 0, 0, 1])
        ):
            raise ValueError("invalid camera clocks or motions")
        last = stamps[0] - 1
        for event in readings:
            if event.source != "tilt" or not last < event.time_us <= stamps[-1]:
                raise ValueError("unpaired tilt")
            last = event.time_us
        axes = [np.eye(3)]
        for rotation in increments[:, :3, :3]:
            axes.append(axes[-1] @ rotation)
        vectors = model.log_rotation(increments[:, :3, :3])
        return cls(start, stamps, increments, tuple(readings), np.stack(axes), vectors)

    def transport(self, times, unit):
        """Transform camera readings into this segment's first visual axes."""
        times = np.asarray(times)
        if (
            unit.shape != (len(times), 3)
            or not np.isfinite(unit).all()
            or not np.all((self.stamps[0] <= times) & (times <= self.stamps[-1]))
        ):
            raise ValueError("outside the connected interval")
        j = np.maximum(1, np.searchsorted(self.stamps, times))
        i = j - 1
        fraction = (times - self.stamps[i]) / (self.stamps[j] - self.stamps[i])
        vector = self.vectors[i] * fraction[:, None]
        theta = np.linalg.norm(vector, axis=1, keepdims=True)
        # Rodrigues, including the zero-rotation limit.
        cross = np.cross(vector, unit)
        moved = (
            unit
            + np.sinc(theta / np.pi) * cross
            + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * np.cross(vector, cross)
        )
        return np.einsum("nij,nj->ni", self.rotations[i], moved)


def segments(rows, tilts):
    times = np.array([r["stamp_us"] for r in rows], dtype=np.int64)
    stops = np.r_[[i for i, row in enumerate(rows) if not row["accepted"]], len(rows)]
    for start, finish in zip(stops, stops[1:]):
        if finish - start <= 1:
            continue
        events = tuple(
            e for e in tilts if times[start] <= e.time_us <= times[finish - 1]
        )
        increments = np.array(
            [row["transform"] for row in rows[start + 1 : finish]], float
        )
        yield Segment.build(int(start), times[start:finish], increments, events)


def load(root, prior):
    histories = {}
    receipts = {}
    for n in TRAIN:
        original, source = recording.reference(root, prior, n, "original")
        rows = original["observations"]
        previous.validate(rows)
        stamps = [r["stamp_us"] for r in rows]
        readings = [e for e in aiding.observations(root, stamps) if e.source == "tilt"]
        parts = tuple(segments(rows, readings))
        histories[n] = parts
        receipts[str(n)] = dict(
            camera=source["exposures"],
            tilt=digest(canonical([(e.time_us, e.camera_vector) for e in readings])),
            count=len(readings),
            segments=len(parts),
            connected=sum(len(s.readings) for s in parts),
        )
    return histories, receipts


def agreement(part, lags=LAGS):
    stamps = np.array([e.time_us for e in part.readings], dtype=np.int64)
    valid = np.flatnonzero(
        (stamps - 1000 * max(lags) >= part.stamps[0])
        & (stamps - 1000 * min(lags) <= part.stamps[-1])
    )
    if len(valid) < 2:
        return {}
    times = stamps[valid]
    vectors = np.array([part.readings[i].camera_vector for i in valid])
    moved = part.transport(
        (times[None, :] - 1000 * np.asarray(lags)[:, None]).ravel(),
        np.tile(vectors, (len(lags), 1)),
    ).reshape(len(lags), len(times), 3)
    results = {}
    for span in DELAYS:
        j = np.searchsorted(times, times + 1000 * span)
        first = np.flatnonzero(j < len(times))
        keep = times[j[first]] - times[first] <= 1000 * (span + 750)
        i = first[keep]
        if not len(i):
            continue
        a, b = moved[:, i], moved[:, j[i]]
        theta = np.arctan2(
            np.linalg.norm(np.cross(a, b), axis=2), np.sum(a * b, axis=2)
        )
        results[span] = np.rad2deg(theta)
    return results


def losses(parts):
    errors = [agreement(s) for s in parts]
    blocks = {}
    for span in DELAYS:
        deviations = np.concatenate([x[span] for x in errors if span in x], axis=1)
        quantiles = np.percentile(deviations, [50, 80], axis=1)
        blocks[str(span)] = dict(
            count=deviations.shape[1],
            median=quantiles[0].tolist(),
            p80=quantiles[1].tolist(),
        )
    cost = np.mean([[d["median"], d["p80"]] for d in blocks.values()], axis=(0, 1))
    return dict(intervals=blocks, objective=cost.tolist())


def choose(data, sections):
    if (
        not sections
        or not set(sections).issubset(TRAIN)
        or len(set(sections)) != len(sections)
    ):
        raise ValueError("invalid timing sections")
    values = np.array([data[str(n)]["objective"] for n in sections])
    if (
        values.shape != (len(sections), len(LAGS))
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
    ):
        raise ValueError("invalid timing scores")
    cost = np.mean(values, axis=0)
    k = min(range(len(cost)), key=lambda i: (cost[i], abs(LAGS[i])))
    return dict(
        lag_ms=LAGS[k],
        zero_deg=float(cost[LAGS.index(0)]),
        best_deg=float(cost[k]),
        boundary=k in (0, len(LAGS) - 1),
    )


def calibrate(root, prior, folder, *, verify=False):
    histories, receipts = load(root, prior)
    values = {str(n): losses(parts) for n, parts in histories.items()}
    fitted = choose(values, TRAIN)
    individual = {str(n): choose(values, (n,)) for n in TRAIN}
    folds = {str(n): choose(values, tuple(k for k in TRAIN if k != n)) for n in TRAIN}
    calibration = dict(
        format="gravity-clock-1",
        data=receipts,
        program=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (aiding, attitude, recording, previous, model)
        },
        lags_ms=list(LAGS),
        values=values,
        fitted=fitted,
        individual=individual,
        folds=folds,
    )
    key = capture.write(folder / "clock.json", calibration, verify)
    return histories, calibration, key


def frozen(folder, expected):
    raw = (folder / "clock.json").read_bytes()
    data = parse(raw)
    if (
        digest(raw) != expected
        or canonical(data) != raw
        or data["format"] != "gravity-clock-1"
        or data["program"] != digest(Path(__file__).read_bytes())
        or data["lags_ms"] != list(LAGS)
        or data["fitted"] != choose(data["values"], TRAIN)
    ):
        raise ValueError("different clock calibration")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    _, calibration, key = calibrate(**vars(p.parse_args()))
    print(calibration["individual"])
    print(calibration["folds"])
    print(calibration["fitted"])
    print(key)


if __name__ == "__main__":
    main()
