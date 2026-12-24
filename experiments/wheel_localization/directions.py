"""Do passive direction checks warn before large drift on corrupted recordings?"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rover_dynamics.episodes import MATCHED
from rover_dynamics.scores import distribution
from rover_replay import polarity as P
from rover_replay.local_motion import PROFILE
from rover_replay.records import canonical, digest, seal

from . import signals as S, model as M, tapes as T, export

SEED = 394627
FAULTS = {"clean": None, "reversed": 0, "late": 20, "side": 0}


def first(flags):
    if flags.ndim != 2 or flags.dtype != np.bool_ or flags.shape[1] == 0:
        raise ValueError("expected time masks")
    return np.where(flags.any(1), flags.argmax(1), flags.shape[1])


def corruption(x, part, kind):
    n, t, channels = x.wheels.shape
    if not channels or kind not in FAULTS or t != 50:
        raise ValueError("direction setup")
    rng = np.random.default_rng([SEED, 43242, int(part == "test")])
    side = rng.integers(2, size=n)
    wheel = rng.integers(channels // 2, size=n) + side * (channels // 2)
    rates = x.wheels.copy()
    start = FAULTS[kind]
    if start is not None:
        if kind == "side":
            groups = rates.reshape(n, t, 2, -1)
            groups[np.arange(n), :, side] *= -1
        else:
            rates[np.arange(n), start:, wheel] *= -1
    return S.Evidence(x.mode, x.u, rates, x.omega), side, wheel


def check(a, side, start, large, visible):
    n, t, _ = a.shape
    alarm = first(a.any(2))
    risk = first(large)
    rows = np.arange(n)
    hit = alarm < t
    use = hit if start is None else hit & (alarm >= start)
    timing = (alarm[use] - (start or 0) + 1) * 100
    any_risk = risk < t
    correct = a[rows, np.minimum(t - 1, alarm), side]
    return dict(
        alerts=int(hit.sum()),
        before_fault=int((hit & ~use).sum()),
        after_onset=int(use.sum()),
        wrong_side=None if start is None else int((use & ~correct).sum()),
        both_sides=int((use & a[rows, np.minimum(t - 1, alarm)].all(1)).sum()),
        risk_warned=int((use & any_risk & (alarm <= risk)).sum()),
        risk_strictly_earlier=int((use & any_risk & (alarm < risk)).sum()),
        missed_visible=int((visible & ~use).sum()) if start is not None else None,
        elapsed_ms=distribution(timing) if len(timing) else None,
    )


def measure(x, truth, net, part, kind):
    corrupted, side, wheel = corruption(x, part, kind)
    prediction = net(corrupted).track(corrupted)
    dist = np.linalg.norm((prediction - truth)[:, :, :2], axis=2)
    start = FAULTS[kind]
    large = dist > 0.08
    a = P.compare(x.mode, corrupted.u, corrupted.wheels)
    speed = abs(corrupted.wheels[np.arange(len(side)), start or 0 :, wheel]) * S.RADIUS
    visible = (speed >= P.SLOW).any(1)
    if kind == "side":
        visible = a.motion[np.arange(len(side)), :, side].any(1)
    return dict(
        n=len(side),
        exceeds=int(large.any(1).sum()),
        exceeds_before=int(large[:, : start or 0].any(1).sum()),
        moved=int(visible.sum()) if start is not None else None,
        end_m=distribution(dist[:, -1]),
        flags={k: check(a.flags(k), side, start, large, visible) for k in P.TESTS},
        key=digest(prediction.tobytes() + a.peer.tobytes() + a.command.tobytes()),
    )


def study(root, models, progress=None):
    net = M.Model.load(models, "mixed")
    if digest(export.package(net)) != PROFILE:
        raise ValueError("changed odometry reader")
    results = {}
    sources = {}
    for part in ("test", *MATCHED):
        tape = T.read(root, part, SEED, 4096 if part == "test" else 768)
        sources[part] = tape.key
        panel = {}
        for layout in S.MODES[1:]:
            x = S.Evidence.select(tape.raw, layout)
            panel[layout] = {k: measure(x, tape.truth, net, part, k) for k in FAULTS}
            if progress:
                progress(part, layout)
        results[part] = panel
    paths = [Path(m.__file__) for m in (S, M, T, P)] + [Path(__file__)]
    return dict(
        scope="synthetic",
        format="wheel-direction-check-1",
        model=net.key,
        sources=sources,
        parts=results,
        code={p.name: digest(p.read_bytes()) for p in paths},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tapes", "models", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = (
        canonical(study(a.tapes, a.models, lambda x, y: print(x, y, flush=True)))
        + b"\n"
    )
    if a.verify:
        if data != a.report.read_bytes():
            raise ValueError("changed direction study")
    else:
        seal(a.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
