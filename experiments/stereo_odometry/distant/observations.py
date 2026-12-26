"""Replay exposure conditioning and seal independently measured angular tracks."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
import hashlib

import numpy as np

from rover_replay.records import canonical, digest, parse
from ..centres import recording, study as earlier
from ..exposure_transfer import capture, reader
from ..trails import record, timing
from ..window.capture import GAP
from . import support

SPACING = 1.5
MAX_TURN = 0.25
LIMIT = 40


def valid_transform(delta):
    return (
        isinstance(delta, np.ndarray)
        and delta.shape == (4, 4)
        and np.isfinite(delta).all()
        and np.array_equal(delta[3], [0, 0, 0, 1])
        and np.linalg.norm(delta[:3, 3]) <= 1.5
        and np.allclose(delta[:3, :3].T @ delta[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        and np.linalg.det(delta[:3, :3]) > 0.99999
    )


class Window:
    """Keep just the initial stereo pair, accumulated camera motion and two clocks."""

    def __init__(self):
        self.index = -1
        self.last = None
        self.failed = False
        self.restart(None)

    def restart(self, pair):
        self.start = self.index
        self.anchor = pair
        self.pose = np.eye(4)

    def update(self, stamp, pair, delta):
        if self.failed:
            raise ValueError("aborted angular reader")
        self.failed = True
        if type(stamp) is not int or (self.last is not None and self.last >= stamp):
            raise ValueError("nonmonotonic camera clock")
        if delta is not None and (
            self.anchor is None
            or pair is None
            or self.last is None
            or stamp - self.last > GAP
            or not valid_transform(delta)
        ):
            raise ValueError("impossible camera transition")
        self.index += 1
        self.last = stamp
        value = None
        if delta is None:
            self.restart(pair)
        else:
            self.pose = self.pose @ delta
            if self.index - self.start > LIMIT or np.trace(
                self.pose[:3, :3]
            ) <= 1 + 2 * np.cos(MAX_TURN):
                self.restart(pair)
            elif np.linalg.norm(self.pose[:3, 3]) >= SPACING:
                begin = perf_counter_ns()
                tracks, info = support.observe(self.anchor, pair, self.pose)
                elapsed = perf_counter_ns() - begin
                value = (self.start, self.index, self.pose, tracks, info, elapsed)
                self.restart(pair)
        self.failed = False
        return value


def pack(tracks):
    return np.column_stack(
        (tracks.anchor, tracks.disparity, tracks.current, tracks.next_disparity)
    ).tolist()


def unpack(data):
    x = np.asarray(data, float)
    if not len(x):
        if x.shape != (0,):
            raise ValueError("empty bearing measurement")
        x = x.reshape(0, 6)
    if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
        raise ValueError("invalid angular measurement")
    return support.Tracks(x[:, :2], x[:, 2], x[:, 3:5], x[:, 5])


def intervals(rows):
    start = 0
    pose = np.eye(4)
    for i, row in enumerate(rows[1:], 1):
        if row["accepted"]:
            pose = pose @ np.array(row["transform"])
            if i - start <= LIMIT and np.trace(pose[:3, :3]) > 1 + 2 * np.cos(MAX_TURN):
                if np.linalg.norm(pose[:3, 3]) < SPACING:
                    continue
                yield start, i, pose
        start = i
        pose = np.eye(4)


def capture_events(source, frames):
    condition = reader.Conditioner("adaptive")
    windows = Window()
    pixel_hash = hashlib.sha256()
    events = []
    costs = []
    for row, state, (number, stamp, pair) in zip(
        source["observations"], source["states"], frames, strict=True
    ):
        if row["frame"] != number or row["stamp_us"] != stamp:
            raise ValueError("unpaired stereo clock")
        for image in (pair.left, pair.right):
            pixel_hash.update(memoryview(image))
        view, actual = condition.prepare(pair)
        if actual != state:
            raise ValueError("changed exposure conditioning")
        delta = np.asarray(row["transform"], float) if row["accepted"] else None
        result = windows.update(stamp, view, delta)
        if result is not None:
            start, end, pose, tracks, info, elapsed = result
            events.append(
                dict(
                    start=start,
                    end=end,
                    pose=pose.tolist(),
                    tracks=pack(tracks),
                    info=info,
                )
            )
            costs.append(elapsed)
    if pixel_hash.hexdigest() != source["received"]:
        raise ValueError("different received images")
    return events, costs


def validate(rows, events):
    for event, (a, b, pose) in zip(events, intervals(rows), strict=True):
        if (
            event["start"] != a
            or event["end"] != b
            or not np.array_equal(event["pose"], pose)
            or len(unpack(event["tracks"])) != event["info"]["tracked"]
        ):
            raise ValueError("different angular interval")


def gather(root, prior, folder, split, *, acquire=False, verify=False, selection=None):
    if split == "eval":
        if not selection or digest((folder / "choice.json").read_bytes()) != selection:
            raise ValueError("missing frozen model")
    elif selection is not None:
        raise ValueError("unexpected choice")
    histories = {}
    receipts = {}
    for section, view, _ in earlier.cases(split):
        baseline, reference = recording.reference(root, prior, section, view)
        rows = baseline["observations"]
        earlier.validate(rows)
        file = folder / f"{section:02d}-{view}.json"
        identity = dict(
            format="distant-correspondence-1",
            section=section,
            view=view,
            reference=reference,
            mode=selection,
            driver=digest(Path(__file__).read_bytes()),
            matcher=digest(Path(support.__file__).read_bytes()),
        )
        if acquire and (verify or not file.exists()):
            frames = capture.receive(record.route(section).frames(root), section, view)
            events, costs = capture_events(baseline, frames)
            validate(rows, events)
            payload = dict(
                identity=identity, events=events, digest=digest(canonical(events))
            )
            capture.write(file, payload, verify)
            print(
                section,
                view,
                len(events),
                round(sum(costs) * 1e-6 / max(1, len(costs)), 3),
                flush=True,
            )
        data = file.read_bytes()
        item = parse(data)
        if (
            canonical(item) != data
            or item["identity"] != identity
            or digest(canonical(item["events"])) != item["digest"]
        ):
            raise ValueError("changed angular evidence")
        validate(rows, item["events"])
        histories[section, view] = (rows, item["events"])
        receipts[file.name] = digest(data)
    key = capture.write(
        folder / f"{split}-tracks.json",
        dict(
            format="distant-capture-1",
            split=split,
            choice=selection,
            files=receipts,
        ),
        verify or not acquire,
    )
    return histories, key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "eval"))
    p.add_argument("--selection")
    p.add_argument("--verify", action="store_true")
    timing.preflight()
    print(gather(acquire=True, **vars(p.parse_args()))[1])


if __name__ == "__main__":
    main()
