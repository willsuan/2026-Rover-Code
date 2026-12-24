"""Archive fixed-endpoint trials when only the tracking feedback changes."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import numpy as np

from corridor_study import panel, score, choice
from rover_dynamics.scores import distribution, paired
from rover_replay.records import digest, canonical
from trajectory_study import trials
from trajectory_study.simulate import TICKS
from . import blocks


def sources():
    files = [Path(__file__), Path(blocks.__file__), Path(score.__file__)]
    return {
        **panel.sources(),
        **{str(x.relative_to(x.parents[2])): digest(x.read_bytes()) for x in files},
    }


def validate(raw, n, arms):
    fields = dict(
        poses=(TICKS + 1, 3),
        commands=(TICKS, 2),
        intended=(TICKS + 1, 3),
        end_twist=(10, 3),
        tilt=(TICKS + 1,),
        low=(TICKS + 1,),
        belly=(TICKS + 1,),
        peak=(TICKS, 11),
    )
    if set(fields) != set(raw):
        raise ValueError("matched trial fields")
    for key, dims in fields.items():
        v = raw[key]
        if (
            v.shape != (n, len(arms), *dims)
            or v.dtype != np.dtype("?" if key in ("low", "belly") else "f8")
            or not np.isfinite(v).all()
        ):
            raise ValueError("invalid matched trial array " + key)
    if not np.array_equal(
        raw["intended"], np.broadcast_to(raw["intended"][:, :1], raw["intended"].shape)
    ):
        raise ValueError("tracking policy changed the reference")
    if (
        not (raw["poses"][:, :, 0] == raw["poses"][:, :1, 0]).all()
        or raw["peak"].min() < 0
    ):
        raise ValueError("unpaired origins or invalid contact")


def collect(c, idx, arms, trial):
    reports = {}
    traces = []
    reference = None
    for name in arms:
        run = trial(name)
        summary = run.summary()
        fingerprint = trials.fingerprint(run.physical)
        frame = digest(run.initial_image.tobytes())
        key = canonical(
            [
                frame,
                summary["declined"],
                summary["knots_m"],
                summary["clearance_m"],
                summary["raised_cells"],
            ]
        )
        if reference is not None and key != reference:
            raise ValueError("different preflight decisions")
        reference = key
        traces.append(panel.capture(run))
        reports[name] = dict(summary=summary, fingerprint=fingerprint)
    data = {k: np.stack([t[k] for t in traces]) for k in traces[0]}
    return dict(index=idx, reference=asdict(c.route), arms=reports, first=frame), data


def repository(root, recipe):
    arms = recipe["arms"]
    return blocks.Archive(
        root / recipe["part"], recipe, lambda raw, n: validate(raw, n, arms)
    )


def recompute(store, course):
    arms = store.recipe["arms"]
    cfg = choice.Settings(**store.recipe["settings"])
    result = {k: [] for k in arms}
    for row, raw in store.read():
        c = course(row["index"])
        if row["reference"] != asdict(c.route) or set(row["arms"]) != set(arms):
            raise ValueError("unmatched course")
        for j, key in enumerate(arms):
            frame = {name: v[j] for name, v in raw.items()}
            points = score.recompute(row["arms"][key], frame, c.route, cfg)
            points["limit_s"] = float(
                0.02 * np.sum(np.max(abs(frame["commands"]), axis=1) >= 0.95 - 1.0e-6)
            )
            result[key].append(points)
    return {
        k: {name: np.array([row[name] for row in values]) for name in values[0]}
        for k, values in result.items()
    }


def report(measures, main):
    first = measures[main]
    for x in measures.values():
        for key in ("declined", "rerouted"):
            if not np.array_equal(x[key], first[key]):
                raise ValueError("unpaired route masks")
    active = ~first["declined"]
    if active.sum() < 2:
        raise ValueError("insufficient driven requests")

    def compare(values):
        return {
            k: values[k]
            for k in (
                "success",
                "strike",
                "unsettled",
                "tracking_m",
                "limit_s",
                "variation_mps",
            )
        }

    def summarize(values):
        return dict(
            **{key: int(values[key].sum()) for key in score.COUNTS},
            started={
                k: distribution(values[k][active]) for k in (*score.METRICS, "limit_s")
            },
        )

    contrasts = {}
    for key, x in measures.items():
        if key != main:
            contrasts[key] = dict(
                gained=int((first["success"] & ~x["success"]).sum()),
                lost=int((x["success"] & ~first["success"]).sum()),
                **paired(compare(first), compare(x)),
            )
    return dict(
        n=len(active),
        started=int(active.sum()),
        arms={k: summarize(x) for k, x in measures.items()},
        main=main,
        minus=contrasts,
    )
