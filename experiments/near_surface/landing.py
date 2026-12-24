"""Inspect the same proposed grip with additional landing exclusions.

The output is an offline diagnostic. No decisions reach the arm controller.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from grip_depth import clearance, placement, pair_review
from grip_depth.contact import DESTINATION
from grasp_revisit import recording as R
from grip_search import choose as B
from rover_replay.records import canonical, parse, digest
from low_obstacles import screen as older
from . import screen as S, measure as M

CHECKS = ("region", *S.METHODS)
BOTH = tuple(k + "_both" for k in S.METHODS)
METHODS = ("height", "first", *CHECKS, *BOTH)
TURNS = (0.0, 0.25, -0.25, 0.50, -0.50, 0.75, -0.75, 1.0, -1.0)


def region(basis):
    a = (np.arange(M.G.WIDTH + 1) - M.G.WIDTH / 2.0) * M.G.PITCH
    b = (np.arange(M.G.HEIGHT + 1) - M.G.HEIGHT / 2.0) * M.G.PITCH
    u, v = np.meshgrid(a, b)
    return np.column_stack(basis.table(u.ravel(), v.ravel()))


def replan(original, background, extra):
    if not original.proposed:
        raise ValueError("no prior proposal")
    for x in (background, extra):
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("invalid observed obstacle")
    if original.landing.obstacles != len(background):
        raise ValueError("different source background")
    if not len(extra):
        return original
    points = np.concatenate((background, extra), axis=0)
    n = 0
    for turn in TURNS:
        landing = placement.orientation(
            points, original.choice.pick, DESTINATION, turn, n
        )
        if landing.allowed:
            return replace(original, landing=landing)
        n = landing.tested
    return B.decline(original, "placement_conflict")


@dataclass(frozen=True)
class Result:
    stage: str
    parent: str
    decisions: dict
    cells: dict
    veto: dict
    initial_selection: bool

    def __post_init__(self):
        if tuple(self.decisions) != METHODS or self.stage not in (
            "parent_declined",
            "unsupported",
            "observed",
        ):
            raise ValueError("incomplete inspection")
        expected = set(S.METHODS) if self.stage == "observed" else set()
        if set(self.cells) != expected or set(self.veto) != expected:
            raise ValueError("inconsistent detector count")
        original = self.decisions["first"]
        if original.proposed == (self.stage == "parent_declined"):
            raise ValueError("inconsistent parent")
        for k, d in self.decisions.items():
            if d.frames != original.frames:
                raise ValueError("changed exposure window")
            if d.proposed and (not original.proposed or d.choice != original.choice):
                raise ValueError("changed grip")
            if k in (*S.METHODS, *BOTH) and self.stage != "observed" and d.proposed:
                raise ValueError("missing observation")
        for k in self.veto:
            a, b = self.decisions[k], self.decisions[k + "_both"]
            if b.proposed != (a.proposed and not self.veto[k]) or (
                b.proposed and b != a
            ):
                raise ValueError("inconsistent pickup veto")


def inspect(spec, rgb, z, models, earlier, screen):
    if not earlier.key or screen.height_key != earlier.key:
        raise ValueError("different height calibration")
    record = R.prepare(spec, rgb, z)
    old = B.inspect(record, models, earlier)
    original = old.decisions["first"]
    decisions = {k: old.decisions[k] for k in ("height", "first")}
    selected = old.decisions["adaptive"].choice.pick is not None

    def stop(cause):
        for k in METHODS:
            if k not in decisions:
                decisions[k] = B.decline(original, cause)
        return Result(cause, old.status, decisions, {}, {}, selected)

    if not original.proposed:
        return stop("parent_declined")
    n = original.frames
    pair = record.initial if n == 5 else record.final
    try:
        basis = M.G.reference(pair)
    except ValueError:
        return stop("unsupported")
    points = placement.background(clearance.cloud(pair), original.choice.pick)
    decisions["region"] = replan(original, points, region(basis))
    try:
        seen = screen.observe(pair, rgb[:, :n], z[:, :n])
        veto = {k: seen.veto(k, original.choice.pick.chosen) for k in S.METHODS}
    except ValueError:
        return stop("unsupported")
    if basis != seen.basis:
        raise ValueError("different registration")
    cells = {}
    for k in S.METHODS:
        extra = seen.obstacles(k)
        cells[k] = len(extra)
        decisions[k] = replan(original, points, extra)
    for k in S.METHODS:
        decisions[k + "_both"] = (
            B.decline(original, "pickup_veto") if veto[k] else decisions[k]
        )
    return Result("observed", old.status, decisions, cells, veto, selected)


def identity():
    return {
        **S.code(),
        "earlier_reader": older.parameters(),
        "search": digest(Path(B.__file__).read_bytes()),
        "landing_check": digest(Path(__file__).read_bytes()),
        "placement": digest(Path(placement.__file__).read_bytes()),
    }


def review(path, models, earlier, screen):
    source = path / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    images = pair_review.read_arrays(path / "frames.npz", spec["sha256"], extended=True)
    result = inspect(spec, *images, models, earlier, screen)
    return dict(
        format="surface-landing-1",
        scope="offline-diagnostic",
        approval=False,
        origin=spec["source"],
        run=spec["run_id"],
        capture=digest(raw),
        models=models.profiles,
        first_ms=spec["first_ms"],
        last_ms=spec["now_ms"],
        reader=identity(),
        threshold=screen.key,
        earlier=earlier.key,
        status=result.stage,
        parent=result.parent,
        initial_selection=result.initial_selection,
        cells=result.cells,
        veto=result.veto,
        decisions={
            k: {
                **R.describe(d),
                "landing_changed": bool(
                    d.proposed
                    and (
                        d.landing.offset_m != result.decisions["first"].landing.offset_m
                        or d.landing.turn_rad
                        != result.decisions["first"].landing.turn_rad
                    )
                ),
            }
            for k, d in result.decisions.items()
        },
    )


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("head", "surface", "prior", "calibration", "weights", "threshold"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    return p


def readers(a, *, demo=False):
    cv.setNumThreads(1)
    models = R.Models.load(a.head, a.surface)
    earlier = older.Rule.load(a.prior, a.calibration)
    screen = S.Screen.load(a.weights, a.threshold, earlier, pilot=demo)
    return models, earlier, screen


def main():
    p = arguments()
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = review(a.capture, *readers(a))
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["status"],
        doc["cells"],
        doc["veto"],
    )


if __name__ == "__main__":
    main()
