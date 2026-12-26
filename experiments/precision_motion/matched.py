"""Join an immutable prediction table to newly rendered cameras, by identity."""

from __future__ import annotations
from dataclasses import dataclass


from keyframe_motion import timing as previous
from visual_motion import scene
from . import capture, panels


def sample(part, pilot, *, glare):
    if part not in panels.TEST or type(pilot) is not bool:
        raise ValueError("unexpected replay")
    ordinary = part in panels.ORDINARY
    if glare and not (ordinary or part.endswith("-normal")):
        return ()
    if ordinary:
        return tuple(range(2) if pilot else (range(64) if glare else range(0, 256, 16)))
    small = part.split("-")[1] in panels.EXTRA
    n = (1 if small else 2) if pilot else (64 if small else 128)
    indices = range(n) if pilot else (range(32) if glare else range(0, n, 16))
    return tuple(i + start for start in (0, n) for i in indices)


@dataclass(frozen=True)
class Replay:
    index: int
    row: dict
    sensors: scene.Acquisition


def regenerate(source, report, rows, *, glare):
    locations = {(row["part"], row["index"]): i for i, row in enumerate(rows)}
    if len(locations) != len(rows):
        raise ValueError("duplicate replay indices")
    count = 0
    for part in panels.TEST:
        keep = sample(part, source.pilot, glare=glare)
        if not keep:
            continue
        repo, items, originals = capture.store(*source.paths, part, source.pilot)
        if report["inputs"][part] != repo.inventory()[1]:
            raise ValueError("measurement source changed")
        for row, _ in originals.read():
            i = row["index"]
            if i not in keep:
                continue
            j = locations[(part, i)]
            expected = dict(row, part=part)
            del expected["full"]
            if rows[j] != expected:
                raise ValueError("control and refinement differ")
            sensors, trace = scene.acquire(items[i].case)
            previous.check(sensors, trace, row)
            count += 1
            yield Replay(j, dict(row, part=part), sensors)
    want = (18 if glare else 90) if source.pilot else 384
    if count != want:
        raise ValueError("missing regenerated exposures")
