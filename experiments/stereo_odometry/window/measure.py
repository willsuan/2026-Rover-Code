"""Run single-stereo refinements only on previously accepted finite disparities."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
import argparse
import io
import cv2
import numpy as np

from rover_replay.records import digest, parse
from study_io import opencv
from . import capture, patch, source, landmarks, bundle

METHODS = ("flow", "plane")


class Frame:
    def __init__(self, view):
        self.surface = patch.Surface(view)
        self.cache = {}

    def evaluate(self, p, d):
        valid = np.isfinite(d)
        out = np.zeros((len(p), len(METHODS), 3))
        out[:, :, 0] = d[:, None]
        wanted = []
        for j in np.flatnonzero(valid):
            k = tuple(p[j])
            if k in self.cache:
                old, value = self.cache[k]
                if old != d[j]:
                    raise ValueError("changed depth between observations")
                out[j] = value
            else:
                wanted.append(j)
        idx = np.asarray(wanted, int)
        if len(set(tuple(v) for v in p[idx])) != len(idx):
            raise ValueError("duplicate stereo samples")
        durations = []
        for k, f in enumerate((patch.bidirectional, patch.estimate)):
            start = perf_counter_ns()
            item = self.surface.pair if k == 0 else self.surface
            result = f(item, p[idx], d[idx])
            durations.append(perf_counter_ns() - start)
            out[idx, k, :] = np.stack(result, axis=-1)
        for j in idx:
            self.cache[tuple(p[j])] = (d[j], out[j].copy())
        return out, len(idx), durations


def check(table, pairs):
    if (
        table.shape != (sum(len(p.tracks) for p in pairs), 2, len(METHODS), 3)
        or table.dtype != float
    ):
        raise ValueError("stereo measurement dimensions")
    d = np.concatenate(
        [np.column_stack((p.tracks.disparity, p.tracks.next_disparity)) for p in pairs]
    )
    value, vertical, used = np.moveaxis(table, -1, 0)
    if (
        np.any(np.isnan(value) != np.isnan(d[..., None]))
        or not np.isfinite(table[..., 1:]).all()
        or np.isinf(value).any()
        or np.any((used != 0) & (used != 1))
        or np.any(abs(vertical) > 0.75)
        or np.any(used.astype(bool) & np.isnan(value))
        or np.any(abs(value - d[..., None]) > 0.8)
        or np.any((used == 0) & ((vertical != 0) | (abs(value - d[..., None]) > 0)))
    ):
        raise ValueError("unexpected depth change")


def survey(frames, pairs, progress=None):
    records = []
    counts = []
    times = []
    history = iter(frames)
    previous = Frame(next(history)[2])
    for i, (pair, (index, t, image)) in enumerate(zip(pairs, history, strict=True), 1):
        if index != pair.index:
            raise ValueError("wrong stereo frame")
        current = Frame(image)
        a = pair.tracks
        first, n, x = previous.evaluate(a.left, a.disparity)
        next_, m, y = current.evaluate(a.next_left, a.next_disparity)
        records.append(np.stack([first, next_], axis=1))
        counts.append(n + m)
        times.append([s + t for s, t in zip(x, y, strict=True)])
        previous = current
        if progress and i % 100 == 0:
            progress(i)
    return np.concatenate(records), counts, times


def code():
    return capture.files(patch, capture) | {
        "refinement": digest(Path(__file__).read_bytes())
    }


def run(root, number, folder, timing, verify=False, progress=None):
    opencv.serial()
    cv2.setRNGSeed(86)
    pairs, key = capture.load(root, number, folder)
    data, counts, times = survey(source.resolve(number).frames(root), pairs, progress)
    check(data, pairs)
    buf = io.BytesIO()
    np.savez_compressed(buf, values=data)
    path = folder / str(number)
    values = capture.publish(path / "patches.npz", buf.getvalue(), verify)
    doc = dict(
        format="window-patches-1",
        scope="recorded",
        capture=key,
        number=number,
        code=code(),
        methods=list(METHODS),
        measurements=values,
        counts=counts,
    )
    signature = capture.record(path / "patches.json", doc, verify)
    capture.record(
        timing,
        dict(
            format="window-patches-time-1",
            source=signature,
            opencv=opencv.verify(),
            ns=times,
        ),
        False,
    )
    return signature


class Adjust:
    def __init__(self, pairs, values):
        self.pairs = pairs
        self.values = values
        self.offset = np.r_[0, np.cumsum([len(p.tracks) for p in pairs])]

    def lookup(self, index):
        i = index - self.pairs[0].index
        if not 0 <= i < len(self.pairs) or self.pairs[i].index != index:
            raise ValueError("unknown adjacent frame")
        return self.values[self.offset[i] : self.offset[i + 1]]

    def solver(self, method):
        k = METHODS.index(method)

        def solve(cam, pairs, *, ratio, iterations):
            obs = landmarks.build(cam, pairs)
            y = obs.measurements.copy()
            # Select only the disparity attached to this exact subpixel point.
            # No new landmark or visibility decision is introduced.
            for j in range(len(pairs) + 1):
                pts = []
                vals = []
                if j > 0:
                    p = pairs[j - 1]
                    pts.append(p.tracks.next_left)
                    vals.append(self.lookup(p.index)[:, 1, k, 0])
                if j < len(pairs):
                    p = pairs[j]
                    pts.append(p.tracks.left)
                    vals.append(self.lookup(p.index)[:, 0, k, 0])
                table = {
                    tuple(a): v
                    for a, v in zip(
                        np.concatenate(pts), np.concatenate(vals), strict=True
                    )
                }
                mask = (obs.camera == j) & np.isfinite(y[:, 2])
                y[mask, 2] = [table[tuple(a)] for a in y[mask, :2]]
            if not np.array_equal(np.isnan(y[:, 2]), np.isnan(obs.measurements[:, 2])):
                raise ValueError("refinement changed depth support")
            return bundle.fit(
                cam, pairs, replace(obs, measurements=y), ratio, iterations
            )

        return solve


def load(folder, number, key, pairs):
    path = folder / str(number)
    raw = (path / "patches.json").read_bytes()
    doc = parse(raw)
    blob = (path / "patches.npz").read_bytes()
    if (
        doc["format"] != "window-patches-1"
        or doc["scope"] != "recorded"
        or doc["capture"] != key
        or doc["number"] != number
        or doc["code"] != code()
        or doc["methods"] != list(METHODS)
        or doc["measurements"] != digest(blob)
    ):
        raise ValueError("unmatched stereo corrections")
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        values = f["values"]
    check(values, pairs)
    return Adjust(pairs, values), digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    p.add_argument("folder", type=Path)
    p.add_argument("timing", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
