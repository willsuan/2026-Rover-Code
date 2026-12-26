"""Capture camera-only estimates and attest the pre-correction matches."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns
import hashlib

import cv2

from rover_replay.records import canonical, digest, parse
from ..exposure_transfer import capture as original
from ..trails import record
from ..window.capture import pack
from . import camera

DEVELOPMENT = (22, 8, 21)
EVALUATION = (12, 20)


@dataclass
class Trial:
    observations: list
    states: list
    before: list
    received: str
    setup: int
    times: list

    def evidence(self):
        return dict(
            observations=self.observations,
            states=self.states,
            before=self.before,
            received=self.received,
        )


def run(frames, convention):
    cv2.setRNGSeed(86)
    started = perf_counter_ns()
    sensor = camera.Reader(convention)
    setup = perf_counter_ns() - started
    pixels = hashlib.sha256()
    rows, states, before, times = [], [], [], []
    for i, (number, stamp, pair) in enumerate(frames):
        pair = replace(pair, left=pair.left.view(), right=pair.right.view())
        for image in (pair.left, pair.right):
            image.flags.writeable = False
            pixels.update(memoryview(image))
        begin = perf_counter_ns()
        a, b = sensor.trails.attempts, sensor.trails.substitutions
        result, state = sensor.update(i, stamp * 1000, pair)
        rows.append(
            record.observation(
                number,
                stamp,
                result,
                sensor.trails.attempts - a,
                sensor.trails.substitutions - b,
            )
        )
        times.append(perf_counter_ns() - begin)
        tracks = sensor.trails.original
        before.append(
            None
            if tracks is None
            else digest(pack(tracks).astype("<f8", copy=False).tobytes())
        )
        states.append(state)
    return Trial(rows, states, before, pixels.hexdigest(), setup, times)


def compare(value, reference, convention):
    if (
        value["received"] != reference["received"]
        or value["states"] != reference["states"]
        or len(value["observations"]) != len(reference["observations"])
        or len(value["before"]) != len(reference["observations"])
    ):
        raise ValueError("exposure or clock mismatch")
    for here, baseline, pre in zip(
        value["observations"], reference["observations"], value["before"], strict=True
    ):
        if (
            here["frame"] != baseline["frame"]
            or here["stamp_us"] != baseline["stamp_us"]
        ):
            raise ValueError("changed exposure index")
        if (pre is None) != (here["observations"] is None):
            raise ValueError("missing detector receipt")
        if not convention.precise and not convention.sample:
            if pre != baseline["observations"] or any(
                here[k] != baseline[k] for k in ("tracks", "recovery", "replaced")
            ):
                raise ValueError("changed matches before ray correction")
        if convention == camera.Centres() and here != baseline:
            raise ValueError("unmodified camera did not reproduce")


def reference(root, prior, section, view):
    if section not in (*DEVELOPMENT, *EVALUATION):
        raise ValueError("unknown section")
    split = next(k for k, v in original.SPLITS.items() if section in v)
    case = (section, view, "adaptive")
    if case not in original.tasks(split):
        raise ValueError("unknown exposure history")
    route = record.route(section)
    identity = original.identity(section)
    path = original.path(prior, *case)
    observations, key = original.load(prior, case, identity, route.times(root))
    manifest = parse((prior / (split + ".json")).read_bytes())
    if (
        manifest["format"] != "radiometry-split-1"
        or manifest["split"] != split
        or manifest["trials"][path.name] != key
    ):
        raise ValueError("different frozen camera observations")
    return observations, dict(source=identity, exposures=key)


def identity(source, convention):
    return dict(
        format="stereo-centres-1",
        convention=asdict(convention),
        reference=source,
        camera=digest(Path(camera.__file__).read_bytes()),
        driver=digest(Path(__file__).read_bytes()),
    )


def path(folder, section, view, name):
    return folder / f"{section:02d}-{view}-{name}.json"


def load(file, source, convention, baseline):
    data = file.read_bytes()
    obj = parse(data)
    if data != canonical(obj) or obj["identity"] != identity(source, convention):
        raise ValueError("changed camera implementation")
    if obj["digest"] != digest(canonical(obj["evidence"])):
        raise ValueError("changed camera evidence")
    compare(obj["evidence"], baseline, convention)
    return obj["evidence"], digest(data)


def generate(
    root, folder, section, view, name, convention, baseline, source, *, verify=False
):
    output = path(folder, section, view, name)
    if verify or not output.exists():
        frames = original.receive(record.route(section).frames(root), section, view)
        trial = run(frames, convention)
        value = trial.evidence()
        compare(value, baseline, convention)
        original.write(
            output,
            dict(
                identity=identity(source, convention),
                evidence=value,
                digest=digest(canonical(value)),
            ),
            verify,
        )
    return load(output, source, convention, baseline)
