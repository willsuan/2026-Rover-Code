"""Frozen five-second drift comparisons on complete matched drive IDs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from rover_dynamics.episodes import MATCHED
from rover_dynamics.scores import distribution, paired, wrapped
from rover_replay.records import canonical, digest, parse, seal

from . import signals as S, tapes as T, model as M

METHODS = ("average", "median", *M.KINDS)


@dataclass(frozen=True)
class Error:
    distance: np.ndarray
    heading: np.ndarray
    path: np.ndarray
    worst: np.ndarray
    scale: np.ndarray
    identity: str


def score(x, velocity, truth, spread=None):
    estimated = S.integrate(velocity, x.omega)
    if truth.shape != estimated.shape or not np.isfinite(truth).all():
        raise ValueError("unaligned truth")
    delta = estimated - truth
    dist = np.linalg.norm(delta[..., :2], axis=2)
    yaw = np.abs(wrapped(delta[..., 2]))
    if spread is None:
        scale = np.ones(len(truth))
    else:
        if (
            spread.shape != x.omega.shape
            or np.min(spread) <= 0
            or not np.isfinite(spread).all()
        ):
            raise ValueError("invalid dispersion")
        # Summing is a scale feature, not an independence assumption. Its
        # multiplier comes from full endpoint errors on the calibration panel.
        scale = spread.astype(float).sum(1) * S.DT
    return Error(
        dist[:, -1],
        yaw[:, -1],
        dist.mean(1),
        dist.max(1),
        scale,
        digest(estimated.tobytes() + scale.tobytes()),
    )


def infer(x, models, truth):
    values = {}
    for k in METHODS:
        if k in M.KINDS:
            m = models[k]
            if m.name != k:
                raise ValueError("model identity")
            result = m(x)
        else:
            result = M.Estimate(S.baseline(x, median=k == "median"), None)
        values[k] = score(x, result.velocity, truth, result.spread)
    return values


def describe(error, reference):
    def upper(a):
        return float(np.quantile(a, 0.95, method="higher"))

    fixed = upper(reference.distance)
    adjusted = upper(reference.distance / reference.scale)
    radius = error.scale * adjusted
    return dict(
        meters=distribution(error.distance),
        above_8cm=int((error.distance > 0.08).sum()),
        radians=distribution(error.heading),
        path_m=distribution(error.path),
        peak_m=distribution(error.worst),
        fixed=dict(radius_m=fixed, covered=int((error.distance <= fixed).sum())),
        scaled=dict(
            multiplier=adjusted,
            covered=int((error.distance <= radius).sum()),
            radius_m=distribution(radius),
        ),
        key=error.identity,
        worst_index=int(np.argmax(error.distance)),
    )


def condition(tape, models, calibration, *, intervals=True):
    by_mode = {}
    a, b = {}, {}
    common = None
    for mode in S.MODES:
        candidates = infer(S.Evidence.select(tape.raw, mode), models, tape.truth)
        by_mode[mode] = {
            k: describe(r, calibration[mode][k]) for k, r in candidates.items()
        }
        for k, e in candidates.items():
            if common is None:
                common = e.heading
            if not np.array_equal(common, e.heading):
                raise ValueError("change of yaw evidence")
            if k != "mixed":
                name = mode + "_vs_" + k
                a[name] = candidates["mixed"].distance
                b[name] = e.distance
        if mode != "six":
            a[mode + "_vs_six"] = candidates["mixed"].distance
    for mode in S.MODES[:-1]:
        b[mode + "_vs_six"] = candidates["mixed"].distance
    return dict(
        n=len(tape),
        source=tape.key,
        rows=by_mode,
        comparison=paired(a, b) if intervals else None,
    )


def weights(root):
    models = {k: M.Model.load(root, k) for k in M.KINDS}
    for k in models:
        row = parse((root / k / "fit.json").read_bytes())
        code = {
            p: digest((T.ROOT / p).read_bytes())
            for p in ("features.py", "model.py", "tapes.py", "signals.py", "train.py")
        }
        if row["code"] != code or row["recipe"]["epochs"] != 32:
            raise ValueError("unmatched odometry fit")
    return models


def evaluate(primary, fresh, root, *, progress=None):
    models = weights(root)
    cal = T.read(primary, "calibration", T.ORIGINAL, 2048)
    calibration = {
        m: infer(S.Evidence.select(cal.raw, m), models, cal.truth) for m in S.MODES
    }
    results = {}
    for label, folder, seed, n in (
        ("fresh", fresh, T.FRESH, 2048),
        ("previous", primary, T.ORIGINAL, 4096),
    ):
        entries = {}
        for part in ("test", *MATCHED):
            tape = T.read(folder, part, seed, n if part == "test" else 1024)
            entries[part] = condition(tape, models, calibration)
            if progress:
                progress(label, part)
        results[label] = entries
    ordinary = T.read(fresh, "test", T.FRESH, 2048)
    stress = {}
    for fault in T.FAULTS[1:]:
        bad = T.read(fresh, "test", T.FRESH, 2048, fault=fault)
        if not np.array_equal(bad.truth, ordinary.truth) or not np.array_equal(
            bad.raw[:, :, :2], ordinary.raw[:, :, :2]
        ):
            raise ValueError("fault changed ground truth or requests")
        stress[fault] = condition(bad, models, calibration, intervals=False)
        if progress:
            progress("fault", fault)
    return dict(
        format="wheel-drift-1",
        scope="synthetic-five-second",
        code=digest(Path(__file__).read_bytes()),
        sources={k: m.key for k, m in models.items()},
        calibration=cal.key,
        parts=results,
        stress=stress,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "fresh", "models", "report"):
        p.add_argument(arg, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = (
        canonical(
            evaluate(
                a.primary,
                a.fresh,
                a.models,
                progress=lambda x, y: print(x, y, flush=True),
            )
        )
        + b"\n"
    )
    if a.verify:
        if a.report.read_bytes() != raw:
            raise ValueError("different drift scores")
    else:
        seal(a.report, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
