"""Measure numerical drift before timing a portable residual forecast."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest
from .. import mechanics, recordings, predict, study, timing, train
from . import export, runtime

MATH = ("standard", "rational")
LIMIT = 1.0e-5
MENUS = ("recorded", "unique", "branch")


def menu(request, index, size, style):
    q = timing.menu(request, index, size)
    if style == "recorded":
        return q
    if style not in MENUS or q.control.shape[1] != 20:
        raise ValueError("unsupported menu")
    steps = q.control
    # Vary both channels after the first ten steps. At the first branch
    # at tick 5 choose up to four continuations, including the recorded one.
    if style == "branch":
        steps[:, :5] = steps[0, :5]
        steps[:, 5:10] = steps[np.arange(size) % 4, 5:10]
    start = 0 if style == "unique" else 10
    # Preserve row zero as the recorded proposal, assign distinct angular
    # requests to other rows. The perturbation is for computation tests only.
    steps[:, start, 1] = steps[0, start, 1] + np.arange(size) * 0.001
    return recordings.Request(q.history, steps)


def distinct(u):
    return len({row[:k].tobytes() for row in u for k in range(1, len(row) + 1)})


def compare(reader, history, u):
    single = reader(history, u, share=False)
    grouped = reader(history, u, share=True)
    if single.updates != u.shape[0] * u.shape[1] or grouped.updates != distinct(u):
        raise ValueError("incorrect number of updates")
    for k in ("pose", "prior", "spread"):
        a, b = getattr(single, k), getattr(grouped, k)
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not np.isfinite(a).all()
            or a.tobytes() != b.tobytes()
        ):
            raise ValueError("reused prefix changed " + k)
    return grouped


def peak(output, reference, prior, spread):
    da = output.pose - reference
    distance = np.linalg.norm(da[:, :, :2], axis=2)
    angle = abs(recordings.wrap(da[:, :, 2]))
    err = abs(output.spread[:, -1] - spread)
    base = abs(output.prior - prior)
    delta = {
        "distance_m": float(distance.max()),
        "angle_rad": float(angle.max()),
        "spread_m": float(err.max()),
        "prior_absolute": float(base.max()),
    }
    if not np.isfinite(list(delta.values())).all() or max(delta.values()) > LIMIT:
        raise ValueError("motion parity exceeded " + str(delta))
    return delta


def reference(roster, q, kind):
    proposal = roster.saturated if kind == "teacher" else roster.commands
    curves, spread, _ = roster.learned(q, kind, False)
    return curves, mechanics.integrate(proposal.rates(q)), spread


def evaluate(reader, q, expected, *, multiple):
    if multiple:
        if not np.all(q.history == q.history[0]):
            raise ValueError("menu histories do not match")
        result = compare(reader, q.history[0], q.control)
    else:
        rows = [
            compare(reader, h, u[None])
            for h, u in zip(q.history, q.control, strict=True)
        ]
        result = runtime.Forecast(
            *[
                np.concatenate([getattr(r, k) for r in rows])
                for k in ("pose", "prior", "spread")
            ],
            sum(r.updates for r in rows),
        )
    return dict(
        **peak(result, *expected),
        plans=len(q.history),
        ticks=int(np.prod(q.control.shape[:2])),
        distinct=result.updates,
        identity=digest(
            b"".join(x.tobytes() for x in (result.pose, result.prior, result.spread))
        ),
    )


def load(args):
    train.setup(train.SEEDS[0])
    roster = predict.Roster.load(args.weights)
    choice = study.validate(args.selection.read_bytes(), args.expected, roster)
    if choice["chosen"] != ["saturated", "teacher"]:
        raise ValueError("different design")
    readers = {}
    archives = {}
    for k in runtime.KINDS:
        raw = export.package(*export.extract(roster, k), k, args.expected)
        archives[k] = digest(raw)
        readers[k] = {
            m: runtime.load(
                args.models / (k + ".npz"), archives[k], args.expected, k, math=m
            )
            for m in MATH
        }
    return roster, readers, archives


def exercise(roster, models, data):
    output = {k: {m: {} for m in MATH} for k in models}

    def add(label, q, *, multiple=False):
        for name, readers in models.items():
            expected = reference(roster, q, name)
            for m, reader in readers.items():
                output[name][m][label] = evaluate(
                    reader, q, expected, multiple=multiple
                )

    for split in ("dev", "grass", "gravel"):
        request = recordings.load(data, split).request
        add(split, request)
        add(split + "-frozen", request.intervene("frozen"))
        if split == "dev":
            for n in (1, 4, 7, 11, 17, 19):
                add("prefix-" + str(n), request.take(slice(0, 48)).prefix(n))
            for size in (1, 7, 48, 128):
                for style in MENUS:
                    for base in (0, 12, 83):
                        add(
                            f"{style}-{size}-{base}",
                            menu(request, base, size, style),
                            multiple=True,
                        )
    return output


def fingerprint():
    root = Path(__file__).resolve().parent
    paths = [
        root / p
        for p in (
            "check.py",
            "export.py",
            "runtime.py",
            "binding.cpp",
            "prior.hpp",
            "residual.hpp",
            "ensemble.hpp",
            "CMakeLists.txt",
            "PROTOCOL.md",
        )
    ]
    paths.append(root.parents[2] / "tools/world_native/motion.hpp")
    return {p.name: digest(p.read_bytes()) for p in paths}


def summarize(result):
    stats = {}
    for kind, implementations in result.items():
        for m, panels in implementations.items():
            stats[kind + "-" + m] = {
                **{
                    k: sum(v[k] for v in panels.values())
                    for k in ("plans", "ticks", "distinct")
                },
                **{
                    k: max(v[k] for v in panels.values())
                    for k in ("distance_m", "angle_rad", "spread_m", "prior_absolute")
                },
            }
    return stats


def cli(description):
    p = argparse.ArgumentParser(description=description)
    for k in ("data", "weights", "selection", "models", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--expected", required=True)
    return p


def main():
    p = cli(__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    roster, models, archives = load(args)
    result = exercise(roster, models, args.data)
    totals = summarize(result)
    report = dict(
        format="recorded-motion-parity-1",
        selection=args.expected,
        source=fingerprint(),
        archives=archives,
        maximum=LIMIT,
        panels=result,
        totals=totals,
    )
    for name, stats in totals.items():
        print(name, stats)
    print(train.write(args.output, canonical(report), args.verify))


if __name__ == "__main__":
    main()
