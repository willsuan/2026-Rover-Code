"""Seeded, synthetic custody trace replay. No device or communications path."""

from __future__ import annotations

from dataclasses import asdict, replace
import random

from .clock import Stamp
from .manip.custody import Assignment, DeliveryBook, Load, Transfer
from .records import canonical, natural, digest


FIRST = Assignment("order-1", 1, "case-A", "rack-A", "zone-B", "parallel", 0.180)
SECOND = Assignment("order-2", 1, "case-C", "rack-C", "zone-D", "parallel", 0.210, 2)
FAULTS = (
    "none",
    "blocked",
    "video",
    "identity",
    "assignment",
    "slip",
    "late_slip",
    "source",
    "destination",
    "unsupported",
    "miss",
    "stuck",
    "replay",
    "timeout",
    "stop",
    "base",
    "early",
    "roll",
)


def sample(order, action, ms, seq, *, epoch=1, drift_m=0.001, bottom_m=None):
    traveling = action == "travel"
    held = action in (
        "lift",
        "retain",
        "depart",
        "travel",
        "arrive",
        "raising",
        "lowering",
    )
    grip = held or action in ("close", "lower")
    source = action in (
        "identify",
        "approach",
        "close",
        "raising",
        "lift",
        "retain",
        "depart",
    )
    station = order.source if source else None if traveling else order.destination
    return Load(
        stamp=Stamp(epoch, ms),
        sequence=seq,
        assignment=order.fingerprint,
        item=order.item,
        station=station,
        class_seen=order.grip,
        video=True,
        stationary_base=not traveling,
        referenced=True,
        route_clear=True,
        left=grip,
        right=grip,
        open=not grip,
        bottom_m=bottom_m if bottom_m is not None else 0.065 if held else 0.0001,
        drift_m=drift_m,
        speed_m_s=0.12 if traveling else 0.001,
        load_n=9.81 * order.mass_kg if held else 0.0,
        miss_m=None if source or traveling else 0.010,
        tip_clear=not grip,
    )


def timeline(seed, order=FIRST, fault="none"):
    rng = random.Random(natural(seed))
    if fault not in FAULTS:
        raise ValueError("fault")
    actions = (
        ["identify", "approach", "close", "raising", "lift"]
        + ["retain"] * 7
        + ["depart"]
        + ["travel"] * rng.randrange(8, 25)
        + ["arrive", "lowering", "lower", "opening", "release"]
        + ["verify"] * 7
    )
    prior = None
    ms = 0
    for seq, action in enumerate(actions, 1):
        ms += rng.randrange(37, 47)
        x = sample(order, action, ms, seq, drift_m=rng.uniform(0, 0.003))
        if action in ("raising", "lowering"):
            x = replace(x, bottom_m=0.018)
        if x.miss_m is not None:
            x = replace(x, miss_m=rng.uniform(0, 0.018))
        if action == "identify" and fault == "source":
            x = replace(x, station=None)
        elif action == "approach" and fault == "blocked":
            x = replace(x, route_clear=False)
        elif action == "close" and fault == "identity":
            x = replace(x, item="other")
        elif action == "retain" and fault == "slip":
            x = replace(x, drift_m=0.012)
        elif action == "retain" and fault == "early":
            action = "depart"
        elif action == "depart" and fault == "base":
            x = replace(x, stationary_base=False)
        elif action == "travel":
            if fault == "video":
                x = replace(x, video=False)
            elif fault == "assignment":
                x = replace(
                    x,
                    assignment=replace(
                        order, revision=order.revision + 1, destination="zone-X"
                    ).fingerprint,
                )
            elif fault == "late_slip":
                x = replace(x, right=False, load_n=0.0)
            elif fault == "stop":
                x = replace(x, stopped=True)
            elif fault == "timeout":
                ms += 120
            elif fault == "replay":
                x = prior
        elif action == "arrive" and fault == "destination":
            x = replace(x, station="zone-X")
        elif action == "lower" and fault == "miss":
            x = replace(x, miss_m=0.080)
        elif action == "lower" and fault == "unsupported":
            x = replace(x, load_n=9.81 * order.mass_kg)
        elif action == "release" and fault == "stuck":
            x = replace(x, tip_clear=False)
        elif action == "verify" and fault == "roll":
            x = replace(x, speed_m_s=0.05)
        yield ms, action, x
        prior = x


def frame(ms, action, x):
    return dict(ms=ms, action=action, observation=asdict(x))


def replay(order, frames, *, run=None):
    if run is None:
        run = Transfer(order, 1, capacity_kg=0.25, grip="parallel")
    if run.order != order:
        raise ValueError("mismatched_run")
    for row in frames:
        if run.terminal:
            raise ValueError("input_after_terminal")
        fields = row["observation"].copy()
        fields["stamp"] = Stamp(**fields["stamp"])
        run.apply(row["ms"], row["action"], Load(**fields))
    if not run.terminal:
        run.stop("truncated")
    return run.receipt()


def trial(seed=630, fault="none", *, detail=False):
    book = DeliveryBook((FIRST, SECOND))
    inputs = {}
    for order in book.orders:
        run = book.begin(order.reference, 1, capacity_kg=0.25, grip="parallel")
        rows = []
        for ms, action, x in timeline(
            seed + order.stage, order, fault if order.stage == 1 else "none"
        ):
            rows.append(frame(ms, action, x))
            run.apply(ms, action, x)
            if run.terminal:
                break
        if run.receipt() != replay(order, rows):
            raise ValueError("custody_divergence")
        inputs[order.reference] = rows
        if run.phase != "verified":
            break
    result = book.receipt()
    departures = [
        e
        for r in result
        for e in r.get("events", [])
        if e["after"] == "carrying" and e["before"] != "carrying"
    ]
    return dict(
        scope="synthetic-custody",
        seed=seed,
        fault=fault,
        outcome=[r["phase"] for r in result],
        reasons=[r.get("reason") for r in result],
        departures=len(departures),
        unconfirmed_departures=sum(
            1
            for d in departures
            if d["before"] != "ready" or d["possession"] != "retained"
        ),
        inputs_sha256=digest(canonical(inputs)),
        ledger_sha256=digest(canonical(result)),
        **(dict(inputs=inputs, ledger=result) if detail else {}),
    )
