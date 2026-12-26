"""Evaluate held-out range estimates and depth-only burst registration faults."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path

import cv2 as cv

import numpy as np
from grasp_revisit import policy as old, recording as R, trial as T
from grip_depth import burst
from rover_replay.clock import Stamp
from rover_replay.records import canonical, digest

from . import bundles, calibrate, motion, rays, summary, train

FAULTS = {
    "unchanged": (0.0, True),
    "quarter": (0.25, True),
    "half": (0.5, True),
    "one": (1.0, True),
    "three": (3.0, True),
    "one_eye_half": (0.5, False),
}
EXTRA = ("wide", "color", "global")
RANGE = ("temporal", *rays.KERNELS, "global", "learned")


@dataclass(frozen=True)
class Global:
    mixture: np.ndarray

    def weights(self, x):
        return np.broadcast_to(self.mixture, (*x.shape[:-1], len(self.mixture)))


def fixed(errors):
    """Solve the convex least-squares fit by enumerating five-kernel supports."""
    k = len(rays.KERNELS)
    if (
        errors.ndim != 2
        or not len(errors)
        or errors.shape[1] != k
        or not np.isfinite(errors).all()
    ):
        raise ValueError("inconsistent fitting residuals")
    x = errors.astype(np.float64)
    gram = (x.T @ x) / len(x)
    options = []
    for bits in range(1, 2**k):
        chosen = np.array([i for i in range(k) if bits & (1 << i)])
        ones = np.ones((len(chosen), 1))
        # Each face of the simplex has a single equality constraint.
        lhs = np.block(
            [[gram[np.ix_(chosen, chosen)], ones], [ones.T, np.zeros((1, 1))]]
        )
        rhs = np.r_[np.zeros(len(chosen)), 1.0]
        w = np.linalg.lstsq(lhs, rhs, rcond=None)[0][:-1]
        if w.min() >= 0 and np.isclose(w.sum(), 1.0):
            full = np.zeros(k)
            full[chosen] = w / w.sum()
            options.append(full)
    best = min(options, key=lambda v: float(v @ gram @ v))
    return Global(best.astype(np.float32))


def extra_scores(pair, rgb, depth, global_filter):
    data = motion.calculate(
        pair, rgb, depth, global_filter, ("wide", "color", "learned")
    )
    result = motion.scores(data)
    result["global"] = result.pop("learned")
    return result


def controls(pilot):
    """Same input draws as the neural fit and same calibration captures."""
    residuals = train.data("fit", pilot)[:, rays.SIZES[0] :]
    filt = fixed(residuals)
    del residuals
    values = {k: [] for k in EXTRA}
    for i in range(12 if pilot else calibrate.COUNT):
        spec, rgb, z = calibrate.unpack(calibrate.samples(calibrate.START + i, i))
        pair = R.prepare(spec, rgb, z).final
        for k, w in extra_scores(pair, rgb, z, filt).items():
            values[k].append(w)
        if (i + 1) % 24 == 0:
            print("controls", i + 1, flush=True)
    limits = {
        k: max(v) if pilot else calibrate.calibration(v) for k, v in values.items()
    }
    return filt, limits


def perturb(item, depth, degrees, eyes=(0, 1)):
    """Renderer intervention. Same noise draws, new depth geometry, frozen RGB."""
    out = depth.copy()
    if degrees:
        for j in eyes:
            look = T.head_data.LOOKS[j]
            changed = replace(
                look, azimuth_rad=look.azimuth_rad + math.radians(degrees)
            )
            frames, _ = T.scene.sequence(
                item.seed,
                item.label,
                item.style,
                look=changed,
                sample=17 + 4 * j,
                count=4,
                barriers=item.obstacles(),
            )
            out[j, 5:] = np.stack([f.depth for f in frames])
    return out


def drift(i, b, global_filter, *, pilot=False):
    item = calibrate.samples((1280005000 if pilot else 1280004000) + i, i)
    spec, rgb, z = calibrate.unpack(item)
    record = R.prepare(spec, rgb, z)
    models = b.readers[0]
    start = old.inspect(record.initial, models.head, models.surface, refine=True)
    requested = old.requests_more(start, record.missing)
    sign = 1 if i // 24 % 2 == 0 else -1
    probes = {}
    for name, (deg, both) in FAULTS.items():
        eyes = (0, 1) if both else (i // 48 % 2,)
        depth = perturb(item, z, sign * deg, eyes)
        probes[name] = {
            **motion.scores(motion.calculate(record.final, rgb, depth, b.model)),
            **extra_scores(record.final, rgb, depth, global_filter),
        }
    return dict(
        seed=item.seed,
        input=digest(canonical(spec)),
        sign=sign,
        single_index=i // 48 % 2,
        requested=requested,
        scores=probes,
    )


def drift_summary(rows, limits):
    results = {}
    for name in FAULTS:
        stopped = {
            k: np.array([r["scores"][name][k] > limits[k] for r in rows], int)
            for k in (*motion.METHODS, *EXTRA)
        }
        results[name] = dict(
            stopped={k: int(v.sum()) for k, v in stopped.items()},
            learned_minus_control_pp={
                k: summary.estimate(stopped["learned"] - x)
                for k, x in stopped.items()
                if k != "learned"
            },
        )
    return dict(n=len(rows), conditions=results)


def exposure(item, index, sample, count):
    frames, _ = T.scene.sequence(
        item.seed,
        item.label,
        item.style,
        look=T.head_data.LOOKS[index],
        sample=sample,
        count=count,
        barriers=item.obstacles(),
    )
    return frames


def accuracy(i, b, global_filter, *, pilot=False):
    seed = (1280006000 if pilot else train.SPLITS["test"][0]) + i
    item = train.case(i, seed)
    metrics, structured = [], []
    counts = []
    for j, look in enumerate(T.head_data.LOOKS):
        rig = T.scene.calibration(item.seed, item.style, look=look)
        target = exposure(item, j, 24, 8)
        target = rays.observe(np.stack([v.depth for v in target]), T.scene.F, rig)
        records = exposure(item, j, 0, 9)
        for window in train.WINDOWS:
            views = records[window]
            depth = np.stack([v.depth for v in views])
            rgb = np.stack([v.rgb for v in views])
            q = rays.observe(depth, T.scene.F, rig)
            f = rays.features(q, rgb)
            stamps = tuple(
                burst.Exposure(Stamp(1, a * 20, 1), a + 1, "fixed", True, v)
                for a, v in enumerate(views)
            )
            base = burst.fuse(stamps, (len(stamps) - 1) * 20 + 10, 1, "fixed")
            mask = np.isfinite(base.depth) & target.valid & q.valid
            if np.count_nonzero(mask) < 1200:
                raise ValueError("insufficient common range support")
            readings = {k: f.estimate(k, b.model) for k in (*rays.KERNELS, "learned")}
            readings["global"] = f.estimate("learned", global_filter)
            readings["temporal"] = q.origin * (q.floor / base.depth - 1.0)

            def errors(region):
                return [
                    float(
                        np.mean(
                            ((readings[k][region] - target.values[region]) * 1000) ** 2,
                            dtype=np.float64,
                        )
                    )
                    for k in RANGE
                ]

            metrics.append(errors(mask))
            near = mask & (np.abs(readings["local"]) > 0.009)
            if int(near.sum()) >= 48:
                structured.append(errors(near))
            counts.append(int(mask.sum()))
    return dict(
        seed=item.seed,
        style=item.style,
        matched=counts,
        structure=dict(zip(RANGE, np.mean(structured, axis=0).tolist(), strict=True))
        if structured
        else None,
        mse_mm2=dict(zip(RANGE, np.mean(metrics, axis=0).tolist(), strict=True)),
    )


def accuracy_summary(rows):
    errors = {k: np.array([d["mse_mm2"][k] for d in rows]) for k in RANGE}
    return dict(
        n=len(rows),
        matched=sum(sum(d["matched"]) for d in rows),
        mse_mm2={k: float(v.mean()) for k, v in errors.items()},
        structure_scenes=sum(row["structure"] is not None for row in rows),
        structure_mse_mm2={
            k: float(
                np.mean([d["structure"][k] for d in rows if d["structure"] is not None])
            )
            for k in RANGE
        },
        learned_minus_control_mm2={
            k: summary.estimate(errors["learned"] - v, percent=False)
            for k, v in errors.items()
            if k != "learned"
        },
    )


def run(pilot=False):
    b = bundles.load()
    global_filter, extra_limits = controls(pilot)
    limits = {**b.limits, **extra_limits}
    data = []
    for fn, n in ((drift, 192), (accuracy, train.SPLITS["test"][1])):
        records = []
        for i in range(8 if pilot else n):
            records.append(fn(i, b, global_filter, pilot=pilot))
            if (i + 1) % 12 == 0:
                print(fn.__name__, i + 1, n, flush=True)
        data.append(records)
    faults, errors = data
    requested = [row for row in faults if row["requested"]]
    return dict(
        format="registered-depth-diagnostics-v1",
        scope="synthetic",
        pilot=pilot,
        models=bundles.KEY,
        limits=limits,
        global_mixture=global_filter.mixture.tolist(),
        conditions=FAULTS,
        code=digest(Path(__file__).read_bytes()),
        summary=dict(
            faults=drift_summary(faults, limits),
            requested=drift_summary(requested, limits) if requested else None,
            accuracy=accuracy_summary(errors),
        ),
        faults=faults,
        errors=errors,
    )


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = run(a.pilot)
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))
    for k, v in doc["summary"]["faults"]["conditions"].items():
        print(k, v["stopped"])
    print("mse_mm2", doc["summary"]["accuracy"]["mse_mm2"])


if __name__ == "__main__":
    main()
