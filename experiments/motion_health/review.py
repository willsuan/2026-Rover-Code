"""Inspect a passive motion trace with fixed synthetic models and cutoffs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np

from rover_dynamics.episodes import END, HISTORY
from rover_dynamics.motion import sides
from rover_dynamics.observations import RADIUS
from rover_dynamics.predict import Model
from rover_dynamics.recording import import_capture
from rover_dynamics.scores import errors
from rover_replay.records import canonical, digest, parse, seal
from .metrics import limit
from .timing import audit
from .predict import Panel


@dataclass(frozen=True)
class Review:
    motion: Model
    diagnostics: Panel
    limits: dict
    identity: str

    @classmethod
    def load(cls, motion, models):
        m = Model.load(motion)
        root = Path(models)
        observer = Panel.load(root / "temporal")
        raw = (root / "score" / "report.json").read_bytes()
        meta = parse(raw)
        scores = (root / "score" / "scores.npz").read_bytes()
        if (
            meta["scope"] != "synthetic-history-diagnostics"
            or m.kind != "adaptive"
            or meta["motion"] != m.identity
            or observer.net.kind != "temporal"
            or meta["models"]["temporal"] != observer.identity
            or meta["archive"] != digest(scores)
            or meta["quantile"] != 0.99
        ):
            raise ValueError("diagnostic or mobility identity")
        keys = ("residual", "discriminant", "temporal")
        with np.load(io.BytesIO(scores), allow_pickle=False) as a:
            thresholds = {k: limit(a["calibration_" + k]) for k in keys}
        if any(meta["limits"][k] != v for k, v in thresholds.items()):
            raise ValueError("diagnostic calibration changed")
        return cls(m, observer, thresholds, digest(raw))

    def inspect(self, capture, *, declared_initial_rest=False, clocks=None):
        if type(declared_initial_rest) is not bool:
            raise ValueError("initial state declaration")
        if clocks is not None and (
            clocks.trace != capture.source_sha256
            or clocks.source != capture.source
            or len(clocks.rows) != len(capture.start_ms) * END + capture.unused_ticks
        ):
            raise ValueError("clock evidence is for a different recording")
        readings = capture.query.history
        evidence = self.diagnostics.scores(readings)
        estimate = self.motion.predict(capture.query)
        # Hold all later sensor records out until the decision has been made.
        reference = np.concatenate(
            (sides(capture.heldout_rates), capture.heldout_yaw_rate[:, :, None]), axis=2
        )
        discrepancy = np.abs(estimate.measured - reference).mean(1)
        delta = None if capture.path is None else errors(estimate.path, capture.path)
        windows = []
        for i, at in enumerate(capture.start_ms):
            rest = declared_initial_rest and i == 0
            checks = {
                k: dict(
                    score=float(values[i]),
                    cutoff=self.limits[k],
                    exceeds=bool(values[i] > self.limits[k]),
                )
                for k, values in evidence.items()
            }
            notes = []
            timing = None
            if clocks is None:
                notes.append("independent_timing_absent")
            else:
                timing = clocks.interval(i * END, HISTORY)
                if any(rec["first_exception"] is not None for rec in timing.values()):
                    notes.append("history_timing_outside_study_or_unresolved")
            if not rest:
                notes.append("history_start_rest_unconfirmed")
            if capture.source != "synthetic":
                notes.append("thresholds_only_tested_in_simulation")
            if capture.path is None:
                notes.append("no_independent_pose")
            windows.append(
                dict(
                    forecast_start_ms=int(at),
                    start_rest_declared=rest,
                    checks=checks,
                    limitations=notes,
                    history_timing=timing,
                    prediction=estimate.path[i].tolist(),
                    mean_abs_left_mps=float(discrepancy[i, 0]),
                    mean_abs_right_mps=float(discrepancy[i, 1]),
                    mean_abs_yaw_rate_radps=float(discrepancy[i, 2]),
                    reference=None
                    if delta is None
                    else {k: float(v[i]) for k, v in delta.items()},
                )
            )
        return dict(
            scope="offline-diagnostics-only",
            input_declaration=capture.source,
            trace=capture.source_sha256,
            clock_evidence=None if clocks is None else clocks.sidecar,
            pose=capture.pose_sha256,
            calibration=self.identity,
            motion=self.motion.identity,
            diagnostics=self.diagnostics.identity,
            nominal_radius_m=RADIUS,
            interval_ms=100,
            unused_ticks=capture.unused_ticks,
            windows=windows,
        )


def evaluate(
    motion,
    models,
    trace,
    output,
    *,
    source,
    pose=None,
    rest=False,
    timing=None,
    verify=False,
):
    data = Path(trace).read_bytes()
    capture = import_capture(
        data,
        source=source,
        pose=None if pose is None else Path(pose).read_bytes(),
    )
    clocks = (
        None
        if timing is None
        else audit(data, Path(timing).read_bytes(), source=source)
    )
    inspection = Review.load(motion, models).inspect(
        capture, declared_initial_rest=rest, clocks=clocks
    )
    raw = canonical(inspection) + b"\n"
    if verify:
        if Path(output).read_bytes() != raw:
            raise ValueError("review mismatch")
    else:
        seal(Path(output), raw)
    return inspection


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("motion", "models", "trace", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--source", choices=("bench", "field", "synthetic"), required=True)
    p.add_argument("--pose", type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--declared-initial-rest", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = evaluate(
        a.motion,
        a.models,
        a.trace,
        a.output,
        source=a.source,
        pose=a.pose,
        timing=a.timing,
        rest=a.declared_initial_rest,
        verify=a.verify,
    )
    print(
        canonical(
            dict(
                trace=r["trace"],
                windows=len(r["windows"]),
                unused_ticks=r["unused_ticks"],
            )
        ).decode()
    )


if __name__ == "__main__":
    main()
