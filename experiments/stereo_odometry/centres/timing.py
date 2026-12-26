"""Single-worker paired clips. Time complete camera updates, excluding pixel assembly."""

from __future__ import annotations

from pathlib import Path
import argparse
import platform

import numpy as np

from rover_replay.records import canonical, digest
from ..exposure_transfer import capture, faults, timing as prior_timing
from ..trails import record, timing as environment
from ..window import timing as original
from . import camera, recording, study


def order(i):
    start = i % len(study.MAIN)
    return study.MAIN[start:] + study.MAIN[:start]


def trial(frames, i):
    names = order(i)
    for name in names:
        recording.run(frames[:4], camera.TRIALS[name])
    measured = []
    expected = {}
    for sequence in (names, names[::-1]):
        times = {}
        for name in sequence:
            result = recording.run(frames, camera.TRIALS[name])
            identity = digest(canonical(result.evidence()))
            if expected.setdefault(name, identity) != identity:
                raise ValueError("changed timed clip")
            times[name] = prior_timing.sample(result)
        measured.append(times)
    return dict(outputs=expected, ns=measured)


def summarize(rows):
    result = {}
    for method in study.MAIN:
        samples = np.asarray([[r["ns"][rep][method] for r in rows] for rep in range(2)])
        if (
            samples.shape != (2, len(rows), original.CLIP)
            or len(rows) == 0
            or samples.min() <= 0
        ):
            raise ValueError("bad duration sample")
        result[method] = [
            {
                "n": int(ms.size),
                "median_ms": float(np.median(ms)),
                "p95_ms": float(np.percentile(ms, 95)),
                "p99_ms": float(np.percentile(ms, 99)),
                "max_ms": float(ms.max()),
                "over100": int((ms > 100).sum()),
            }
            for ms in samples * 1.0e-6
        ]
    return result


def benchmark(root, prior, folder, out, development):
    parallel = environment.preflight()
    _, source = study.gather(root, prior, folder, "eval", development=development)
    rows = []
    for n in recording.EVALUATION:
        route = record.route(n)
        size = route.last - route.first + 1
        for index, clip in enumerate(original.clips(route.frames(root), size)):
            for view in faults.VIEWS:
                frames = [
                    (number, stamp, faults.apply(pair, n, number - route.first, view))
                    for number, stamp, pair in clip
                ]
                row = trial(frames, len(rows))
                rows.append(dict(section=n, clip=index, view=view, **row))
            print(f"{n:02d} clip {index + 1}", flush=True)
    if len(rows) != len(recording.EVALUATION) * 4 * len(faults.VIEWS):
        raise ValueError("incomplete measurements")
    return capture.write(
        out,
        dict(
            format="centre-timing-1",
            source=source,
            driver=digest(Path(__file__).read_bytes()),
            clips=digest(Path(original.__file__).read_bytes()),
            sample=digest(Path(prior_timing.__file__).read_bytes()),
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            trials=rows,
            summary=summarize(rows),
            by_view={
                v: summarize([r for r in rows if r["view"] == v]) for v in faults.VIEWS
            },
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--development", required=True)
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
