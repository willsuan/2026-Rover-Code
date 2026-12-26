"""Reproduce a warning and the consequences of four simulated reaction delays."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rover_dynamics.run import Motor
from rover_dynamics.scene import Contact, Patch, Scene
from rover_replay.records import digest, parse
from stop_replay.recorder import Recorder
from . import stop_trial, warning


FIXTURE = Path(__file__).with_name("B129.json")
SHA256 = "8585b50077f8933a04ad2e21209272851d647996641a0b3419bbedb92400d5c8"


EXAMPLES = {
    "B/129": (FIXTURE, SHA256),
    "D/172": (
        Path(__file__).with_name("D172.json"),
        "4772df1d32cb2da5e0463f04f6f486a2c92fefb5a9b890d5db8dcab765c7b992",
    ),
}


def load(raw=None, *, road="B/129"):
    fixture, expected = EXAMPLES[road]
    data = fixture.read_bytes() if raw is None else raw
    if digest(data) != expected:
        raise ValueError(f"{road} source changed")
    return parse(data)


def observe(sensors):
    """Replay the available poses and body velocity one decision at a time."""
    monitor = warning.Monitor(
        np.asarray(sensors["intended"]), np.asarray(sensors["origin"]), sensors["boxes"]
    )
    return warning.first_alerts(
        monitor.observe(q, p, v)
        for q, p, v in zip(
            sensors["applied"],
            sensors["feedback"],
            sensors["body_velocity"],
            strict=True,
        )
    )


def reconstruct(simulator):
    spec = simulator["scene"]
    scene = Scene(
        **dict(
            spec,
            payload_xy=tuple(spec["payload_xy"]),
            contact=Contact(**spec["contact"]),
            patches=tuple(Patch(**p) for p in spec["patches"]),
        )
    )
    motor = {k: tuple(values) for k, values in simulator["motor"].items()}
    changes = np.array(simulator["changes"])
    indices = changes[:, 0].astype(int)
    repeats = np.diff(np.r_[indices, simulator["ticks"]])
    if (
        indices[0] != 0
        or np.any(repeats <= 0)
        or not np.array_equal(indices, changes[:, 0])
        or simulator["ticks"] != 410
    ):
        raise ValueError("demand intervals")
    commands = changes[:, 1:].repeat(repeats, axis=0)
    reference = Recorder(scene, Motor(**motor)).simulate(commands)
    raw = dict(
        commands=commands,
        poses=reference.trace.pose,
        peak=reference.contact.peak,
        end_twist=reference.trace.twist[-10:],
    )
    return SimpleNamespace(ground=scene, motor=motor), raw


def nearest(course, raw, cut, trial):
    """Optional full-environment check of physical suspension clearance."""
    from . import crossing

    view = dict(
        raw,
        commands=stop_trial.request_copy(raw["commands"], cut),
        peak=trial.recording.contact.peak,
    )
    obstacles = crossing.inspect(course, view, trial.recording.key)
    return min((b["nearest"] for b in obstacles), key=lambda x: x["gap_m"])


def demonstrate(*, verify=False, gaps=False, road="B/129"):
    example = load(road=road)
    alarms = observe(example["sensors"])
    cuts = stop_trial.schedule(alarms)
    # Neither the ground nor the archived demands are visible to the detector.
    course, raw = reconstruct(example["simulator"])
    baseline, trials = stop_trial.interventions(course, raw, cuts)
    keys = dict(
        alarms=alarms,
        reference=baseline.key,
        cuts={str(t): trial.recording.key for t, trial in trials.items()},
    )
    if verify and keys != example["expected"]:
        raise ValueError("different warning or solver trajectory")
    control = baseline.contact.describe(next(iter(trials.values())).model)
    return dict(
        alarms=alarms,
        original=control,
        gaps={t: nearest(course, raw, t, b) for t, b in trials.items()} if gaps else {},
        branches={t: b.measure() for t, b in trials.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--road", choices=EXAMPLES, default="B/129")
    p.add_argument(
        "--verify", action="store_true", help="require exact stored trace fingerprints"
    )
    p.add_argument(
        "--gaps",
        action="store_true",
        help="replay physical capsule gaps in the full environment",
    )
    args = p.parse_args()
    result = demonstrate(verify=args.verify, gaps=args.gaps, road=args.road)
    alarm = result["alarms"]["twist"]
    base = result["original"]
    print(f"{args.road} candidate, selected synthetic illustration")
    print("First twist warning", alarm, "ms")
    event = "none" if base["first_ms"] is None else f"{base['first_ms']} ms"
    print(f"Original first strike {event}, peak {base['peak_n']:.2f} N")
    print("Delay ms   Cut ms   First strike ms   Peak N   Travel after cut mm")
    for t, r in result["branches"].items():
        first = "none" if r["first_ms"] is None else str(r["first_ms"])
        print(
            f"{t - alarm:8d} {t:8d} {first:17s} {r['peak_n']:7.2f} {r['travel_after_m'] * 1000:21.2f}"
        )
    for t, r in result["gaps"].items():
        print(
            f"Cut {t} ms, closest shaft {r['component']}, {1000 * r['gap_m']:.4f} mm at {r['ms']} ms"
        )
    print("Every permanent cut forfeits completion. No hardware timing inference.")


if __name__ == "__main__":
    main()
