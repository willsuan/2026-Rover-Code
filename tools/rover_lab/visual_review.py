"""Offline, synchronized stereo / gyro / command review. No sensor or motor access."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

import rate_review as drive
import stereo_replay as stereo
from rover_replay import rate_stream as R
from rover_replay.records import canonical, parse, digest, natural, identifier, finite
from visual_motion import (
    geometry as G,
    online as O,
    profile as P,
    evidence as E,
    fusion as F,
)

FORMAT = "body-camera-record-1"
FIELDS = {
    "format",
    "origin",
    "run",
    "epoch",
    "source",
    "calibration",
    "axes",
    "units",
    "body_from_optical",
    "usable_rows",
    "up_at_rest",
    "rates_sha256",
    "camera_sha256",
    "pairs",
    "gyro",
}
MEASURE = {"index", "taken", "received_ms", "healthy", "known_stationary", "rad_s"}
MS = 1_000_000


def vector(value, n):
    if type(value) is not list or len(value) != n or not finite(*value):
        raise ValueError("invalid numeric vector")
    return np.array(value, dtype=float)


def validate_imu(document, launch, rows):
    if type(document["gyro"]) is not list or len(document["gyro"]) != len(rows):
        raise ValueError("missing gyro reading")
    values = []
    previous = 0
    for i, (item, packet) in enumerate(zip(document["gyro"], rows, strict=True)):
        if (
            type(item) is not dict
            or set(item) != MEASURE
            or natural(item["index"]) != i
            or item["healthy"] is not True
            or item["known_stationary"] is not packet.known_stationary
        ):
            raise ValueError("gyro status")
        taken = R.Stamp(**item["taken"])
        ready = natural(item["received_ms"])
        if (
            taken.epoch != launch.epoch
            or taken.ms != packet.taken.ms
            or taken.error_ms + packet.taken.error_ms > 2
            or not max(taken.ms + taken.error_ms, previous)
            <= ready
            < taken.expires(R.TICK_MS)
        ):
            raise ValueError("unaligned inertial measurement")
        previous = ready
        values.append(vector(item["rad_s"], 3))
    a = np.stack(values)
    bias = a[: R.ZERO].mean(axis=0)
    if (
        np.max(abs(a[: R.ZERO + 1])) > 0.075
        or np.max(abs(bias)) > 0.025
        or np.max(abs(a)) > 20
    ):
        raise ValueError("gyro zero or range")
    return a[R.ZERO :] - bias, bias


def binding(folder, body, launch, origin, rates_key, rows):
    if (
        type(body) is not dict
        or set(body) != FIELDS
        or body["format"] != FORMAT
        or body["origin"] != origin
        or body["run"] != launch.run
        or natural(body["epoch"], 1) != launch.epoch
        or body["rates_sha256"] != rates_key
        or body["axes"] != "forward-left-up"
        or body["units"] != "ms-radps-m"
        or launch.layout not in E.MODES
    ):
        raise ValueError("unmatched camera and rates")
    for key in ("source", "calibration"):
        identifier(body[key])
    raw = drive.read(folder / "run.json")
    if digest(raw) != body["camera_sha256"]:
        raise ValueError("different camera manifest")
    spec = parse(raw)
    camera = stereo.header(spec)
    for key in ("serial", "calibration", "frame"):
        identifier(spec[key])
    pairs = body["pairs"]
    if (
        spec["run"] != launch.run
        or spec["epoch"] != launch.epoch
        or spec["origin"] != origin
        or camera.width < ((camera.span + 15) // 16) * 16 + 16
        or type(pairs) is not list
        or type(spec["observations"]) is not list
        or len(pairs) != 1 + (len(rows) - R.ZERO - 1) // R.BLOCK
        or len(spec["observations"]) != sum(k is not None for k in pairs)
    ):
        raise ValueError("camera opportunities")
    data = body["body_from_optical"]
    if type(data) is not list or len(data) != 4:
        raise ValueError("camera transform")
    transform = np.stack([vector(z, 4) for z in data])
    mount = G.Mount(camera, transform, body["usable_rows"])
    return mount, spec


def exposures(folder, mount, spec, body, rows):
    """A null slot means a known lost pair. Every delivered pair must match."""
    timeline = stereo.Timeline(spec)
    records = iter(spec["observations"])
    seen = set()
    used = set()
    for j, pair in enumerate(body["pairs"]):
        if pair is None:
            yield None
            continue
        if type(pair) is not dict or set(pair) != {"sample", "sha256"}:
            raise ValueError("pair reference")
        row = next(records)
        name = identifier(pair["sample"])
        reason = timeline.check(row)
        if reason or name in seen or row["sample"] != name:
            raise ValueError(reason or "repeated or reordered stereo")
        seen.add(name)
        expected = rows[R.ZERO + j * R.BLOCK].taken
        imu = R.Stamp(**body["gyro"][R.ZERO + j * R.BLOCK]["taken"])
        uncertainty = max(expected.error_ms, imu.error_ms) * MS + row["clock_bound_ns"]
        if (
            max(abs(row[k] - expected.ms * MS) for k in ("left_ns", "right_ns"))
            + uncertainty
            > 2 * MS
            or row["ready_ns"] - expected.ms * MS + uncertainty >= 100 * MS
            or row["ready_ns"]
            < max(row["left_ns"], row["right_ns"]) + row["clock_bound_ns"]
        ):
            raise ValueError("exposure alignment")
        filename = row["file"]
        if type(filename) is not str:
            raise ValueError("invalid stereo file")
        path = folder / filename
        if (
            not path.is_file()
            or path.name != filename
            or path.suffix != ".npz"
            or path.is_symlink()
            or path.resolve().parent != folder.resolve()
            or filename in used
            or path.stat().st_size
            > 2 * mount.calibration.width * mount.calibration.height + 16384
        ):
            raise ValueError("image path or size")
        used.add(filename)
        blob = path.read_bytes()
        if digest(blob) != pair["sha256"]:
            raise ValueError("stereo payload changed")
        yield stereo.decode(blob, mount.calibration)


def compatible(mount, nominal):
    return (
        mount.calibration == nominal.calibration
        and mount.usable_rows == nominal.usable_rows
        and np.allclose(
            mount.body_from_optical, nominal.body_from_optical, atol=1.0e-10, rtol=0.0
        )
    )


@dataclass(frozen=True)
class Recording:
    """Checked rate, inertial and camera manifests. Each frame is verified on read."""

    root: Path
    origin: str
    launch: R.Launch
    rows: list
    rates: bytes
    rate_report: dict
    blob: bytes
    body: dict
    mount: G.Mount
    spec: dict
    gyro: np.ndarray
    bias: np.ndarray
    up: np.ndarray

    def frames(self):
        return exposures(
            self.root / "frames", self.mount, self.spec, self.body, self.rows
        )

    def requests(self):
        return np.array([x.request for x in self.rows[R.ZERO + 1 :]])


def open_recording(root):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    rates = drive.read(root / "rates.json")
    origin, launch, rows = drive.decode(rates)
    rate_report = drive.review(rates)
    blob = drive.read(root / "body.json")
    body = parse(blob)
    folder = root / "frames"
    mount, spec = binding(folder, body, launch, origin, digest(rates), rows)
    gyro, bias = validate_imu(body, launch, rows)
    up = vector(body["up_at_rest"], 3)
    return Recording(
        root,
        origin,
        launch,
        rows,
        rates,
        rate_report,
        blob,
        body,
        mount,
        spec,
        gyro,
        bias,
        up,
    )


def review(root):
    rec = open_recording(root)
    launch, rows, gyro, body, mount = (
        rec.launch,
        rec.rows,
        rec.gyro,
        rec.body,
        rec.mount,
    )
    frames = rec.frames()
    gate, nominal = P.load()
    matched = compatible(mount, nominal)
    main = F.PRIMARY if matched else "guard"
    readers = {
        name: O.Reader(launch.layout, name)
        for name in ("local", "gyro", "direct", "guard")
        if name != main
    }
    stream = O.Track(
        launch.layout, main, mount, rec.up, next(frames), gate if matched else None
    )
    requests = rec.requests()
    wheel = None
    if launch.layout == "six":
        samples = np.array([x.rates for x in rows])
        wheel = samples[R.ZERO :] - samples[: R.ZERO].mean(axis=0)
    blocks = []
    for i, frame in enumerate(frames, 1):
        j = (i - 1) * R.BLOCK
        sl = slice(j, j + R.BLOCK + 1)
        result = stream.update(
            i,
            requests[j : j + R.BLOCK],
            None if wheel is None else wheel[sl],
            gyro[sl],
            frame,
        )
        image = result.optical
        q = result.summary.tolist()
        methods = {main: asdict(result.motion)}
        for k, r in readers.items():
            methods[k] = asdict(
                r.feed(
                    i,
                    tuple(q[:2]),
                    tuple(q[2:-1]),
                    q[-1],
                    image.solutions,
                    image.quality,
                )
            )
        slot = R.ZERO + i * R.BLOCK
        blocks.append(
            dict(
                index=i,
                taken_ms=rows[slot].taken.ms,
                frame=body["pairs"][i],
                observer=methods,
                reasons=dict(zip(E.OPTICAL, image.refusals, strict=True)),
                turn_difference_radps=float(
                    q[-1] - rec.rate_report["blocks"][i - 1]["heading_radps"]
                ),
                quality=image.quality.tolist(),
                solutions=image.solutions.tolist(),
            )
        )
    return dict(
        format="body-camera-review-1",
        origin=rec.origin,
        scope="passive-diagnostic",
        launch=asdict(launch),
        key=launch.key,
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        camera_sha256=body["camera_sha256"],
        camera=rec.spec["serial"],
        imu=body["source"],
        gyro_bias_radps=rec.bias.tolist(),
        camera_profile=P.PROFILE if matched else None,
        method=main,
        layout=launch.layout,
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        intervals=len(blocks),
        missing=sum(not any(x["observer"][main]["available"]) for x in blocks),
        blocks=blocks,
    )


def score(root, report, ref):
    actual = review(root)
    if canonical(actual) + b"\n" != report:
        raise ValueError("changed visual review")
    return compare(actual, report, ref, "visual-score-1")


def reference_for(actual, ref):
    """Validate the full survey against the recording even across failed estimates."""
    doc = parse(ref)
    if (
        type(doc) is not dict
        or set(doc) != {"format", "origin", "key", "source", "independent", "readings"}
        or doc["format"] != "initial-body-poses-1"
        or doc["independent"] is not True
        or doc["origin"] != actual["origin"]
        or doc["key"] != actual["key"]
        or identifier(doc["source"])
        in (actual["launch"]["source"], actual["imu"], actual["camera"])
        or type(doc["readings"]) is not list
        or len(doc["readings"]) != actual["intervals"]
    ):
        raise ValueError("unmatched pose reference")
    reference = []
    for row, value in zip(doc["readings"], actual["blocks"], strict=True):
        if (
            type(row) is not dict
            or set(row) != {"taken_ms", "x_m", "y_m", "yaw_rad", "valid"}
            or row["valid"] is not True
            or natural(row["taken_ms"]) != value["taken_ms"]
        ):
            raise ValueError("reference clock or validity")
        q = vector([row["x_m"], row["y_m"], row["yaw_rad"]], 3)
        if np.max(abs(q)) > 100:
            raise ValueError("reference range")
        reference.append(q)
    return np.stack(reference)


def compare(actual, report, ref, score_format):
    """Called with an independently regenerated report, never a saved estimate alone."""
    truth = reference_for(actual, ref)
    results = {}
    for k in actual["blocks"][0]["observer"]:
        p = [x["observer"][k]["pose"] for x in actual["blocks"]]
        delta = np.array([[z["x"], z["y"], z["yaw"]] for z in p]) - truth
        d = np.linalg.norm(delta[:, :2], axis=1)
        results[k] = dict(
            end_m=float(d[-1]),
            mean_m=float(d.mean()),
            peak_m=float(d.max()),
            heading_rad=float(
                abs(np.arctan2(np.sin(delta[-1, 2]), np.cos(delta[-1, 2])))
            ),
        )
    return dict(
        format=score_format,
        key=actual["key"],
        origin=actual["origin"],
        review=digest(report),
        reference=digest(ref),
        intervals=actual["intervals"],
        missing=actual["missing"],
        methods=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("both --reference and --score are required for scoring")
    try:
        if a.reference:
            record = score(a.recording, drive.read(a.review), drive.read(a.reference))
            output = a.score
        else:
            record = review(a.recording)
            output = a.review
        print(
            drive.save(output, record, a.verify),
            record["origin"],
            record["intervals"],
            record["missing"],
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        BadZipFile,
        cv2.error,
    ) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
