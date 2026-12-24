"""Measure warning time on independent cases and retain all misses."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rover_replay import direction_check as C, polarity as P
from rover_replay.records import canonical, digest, seal
from rover_replay.local_motion import PROFILE
from rover_dynamics.episodes import MATCHED
from rover_dynamics.scores import paired
from . import directions as D, signals as S, tapes as T, model as M, export

SEED = 462539


def compare(x, y, net, part, kind):
    c, side, w = D.corruption(x, part, kind)
    n = len(w)
    start = D.FAULTS[kind]
    guess = net(c).track(c)
    error = np.linalg.norm((guess - y)[:, :, :2], axis=2)
    large = error > 0.08
    risk = D.first(large)
    a, b = C.compare(c.mode, c.u, c.wheels)
    old = a.flags("either")
    candidate = old | b
    visible = (abs(c.wheels[np.arange(n), start or 0 :, w]) * S.RADIUS >= P.SLOW).any(1)
    if kind == "side":
        visible = a.motion[np.arange(n), :, side].any(1)
    primary = None
    if part == "test" and x.mode == "six" and kind == "side":
        exposed = risk < len(error[0])

        def early(mask):
            return dict(early=(D.first(mask.any(2)) < risk)[exposed])

        primary = paired(early(candidate), early(old))
    return dict(
        n=n,
        exceeds=int(large.any(1).sum()),
        prior=int(large[:, : start or 0].any(1).sum()),
        moved=int(visible.sum()) if start is not None else None,
        primary=primary,
        previous=D.check(old, side, start, large, visible),
        extended=D.check(candidate, side, start, large, visible),
        key=digest(guess.tobytes() + old.tobytes() + candidate.tobytes()),
    )


def study(folder, models, progress=None):
    net = M.Model.load(models, "mixed")
    if digest(export.package(net)) != PROFILE:
        raise ValueError("changed model")
    sources = {}
    results = {}
    for part in ("test", *MATCHED):
        t = T.read(folder, part, SEED, 2048 if part == "test" else 512)
        sources[part] = t.key
        results[part] = {}
        for m in S.MODES[1:]:
            x = S.Evidence.select(t.raw, m)
            results[part][m] = {k: compare(x, t.truth, net, part, k) for k in D.FAULTS}
            if progress:
                progress(part, m)
    paths = [Path(m.__file__) for m in (S, M, T, P, D, C)] + [Path(__file__)]
    return dict(
        scope="synthetic",
        format="direction-confirmation-1",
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
            raise ValueError("changed confirmation")
    else:
        seal(a.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
