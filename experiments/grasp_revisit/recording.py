"""Review a timed stationary RGB-D capture with a fixed four-way comparison."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
from zipfile import BadZipFile
import cv2

from grip_depth import pair_review as paired
from grip_depth.head_observer import HeadObserver
from grip_depth.surface import Surface
from rover_replay.records import canonical, parse, digest, natural, seal
from . import policy


@dataclass(frozen=True)
class Models:
    head: HeadObserver
    surface: Surface
    profiles: dict

    @classmethod
    def load(cls, h, s):
        identities = {}
        for p, k in ((h, "head"), (s, "surface")):
            for suffix in (".json", ".onnx"):
                filename = k + suffix
                identities[filename] = digest((p / filename).read_bytes())
        return cls(HeadObserver(h), Surface(s), identities)


@dataclass(frozen=True)
class Capture:
    initial: tuple
    final: tuple
    missing: float
    first_ms: int
    last_ms: int


def prepare(record, rgb, depth):
    if type(record) is not dict or "first_ms" not in record:
        raise ValueError("first decision timestamp")
    first = natural(record["first_ms"])
    full = dict(record)
    del full["first_ms"]
    later = tuple(paired.prepare(full, rgb, depth, extended=True))
    if first >= full["now_ms"] or any(
        min(c[5]["depth_ms"], c[5]["image_ms"]) - c[5]["error_ms"] <= first
        for c in full["frames"]
    ):
        raise ValueError("first decision overlaps the next pair")
    summary = dict(
        full,
        schema=paired.FORMAT,
        now_ms=first,
        frames=[rows[:5] for rows in full["frames"]],
    )
    initial = tuple(paired.prepare(summary, rgb[:, :5], depth[:, :5]))
    return Capture(
        initial, later, policy.missing_fraction(depth[:, :5]), first, full["now_ms"]
    )


def compare(capture, models):
    decisions = {}
    for refine in (False, True):

        def evaluate(later, *, fine=refine):
            return policy.inspect(
                capture.final if later else capture.initial,
                models.head,
                models.surface,
                refine=fine,
                frames=9 if later else 5,
            )

        start = evaluate(False)
        decisions["fine" if refine else "current"] = start
        decisions["adaptive" if refine else "longer"] = policy.finish(
            start,
            capture.missing,
            capture.initial,
            lambda: (capture.final, evaluate(True)),
        )
    return {k: decisions[k] for k in policy.POLICIES}


def describe(inspection):
    c = inspection.choice
    proposal = None
    if inspection.proposed:
        q = c.pick
        proposal = dict(
            view=q.chosen.index, pixel=list(q.chosen.pixel), surface_score=q.score
        )
    return dict(
        proposed=inspection.proposed,
        initial=inspection.first,
        outcome=inspection.reason,
        frames=inspection.frames,
        prior_cluster=inspection.prior_cluster,
        identity=c.identity,
        axis_difference_rad=c.axis_error,
        cross_error_m=c.cross_error,
        point_difference_m=c.gap,
        proposal=proposal,
        landing=None
        if inspection.landing is None
        else {
            k: v
            for k, v in asdict(inspection.landing).items()
            if k in ("allowed", "tested", "obstacles")
        },
    )


def review(folder, models):
    source = folder / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    images = paired.read_arrays(folder / "frames.npz", spec["sha256"], extended=True)
    capture = prepare(spec, *images)
    decisions = compare(capture, models)
    return dict(
        format="grasp-revisit-1",
        scope="offline-diagnostic",
        approval=False,
        origin=spec["source"],
        run=spec["run_id"],
        models=models.profiles,
        capture=digest(raw),
        first_ms=capture.first_ms,
        last_ms=capture.last_ms,
        missing_fraction=capture.missing,
        decisions={k: describe(v) for k, v in decisions.items()},
    )


def save(path, data, verify):
    if verify:
        if data != path.read_bytes():
            raise ValueError("changed replay " + path.name)
    else:
        seal(path, data)
    return digest(data)


def fixture(folder, seed, style, case, label, *, verify=False):
    from grip_depth.barriers import layout

    spec, raw = paired.encoded_fixture(
        seed, style, label, False, barriers=layout(seed, case), extended=True
    )
    spec["first_ms"] = 90
    save(folder / "frames.npz", raw, verify)
    return save(folder / "capture.json", canonical(spec) + b"\n", verify)


def main():
    from grip_depth.barriers import CASES
    from grip_depth.scene import DISTORTIONS
    from grip_depth.head_data import TRAIN_TOOLS, HELD_TOOLS

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    example = sub.add_parser("fixture")
    example.add_argument("folder", type=Path)
    example.add_argument("--seed", type=int, default=41353000)
    example.add_argument("--case", choices=CASES, default="empty")
    example.add_argument("--style", choices=DISTORTIONS, default="holes")
    example.add_argument(
        "--label", choices=("pick", *TRAIN_TOOLS, *HELD_TOOLS), default="pick"
    )
    run = sub.add_parser("inspect")
    for k in ("folder", "head", "surface", "output"):
        run.add_argument(k, type=Path)
    for command in (example, run):
        command.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    try:
        if a.task == "fixture":
            print(
                fixture(
                    a.folder,
                    natural(a.seed, 1, 2**31),
                    a.style,
                    a.case,
                    a.label,
                    verify=a.verify,
                )
            )
        else:
            result = review(a.folder, Models.load(a.head, a.surface))
            key = save(a.output, canonical(result) + b"\n", a.verify)
            print(key, {k: v["outcome"] for k, v in result["decisions"].items()})
    except (
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        OSError,
        BadZipFile,
        cv2.error,
        RecursionError,
        IndexError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
