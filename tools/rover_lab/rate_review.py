"""Replay checked direction and motion evidence from a single local recording."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from rover_replay import direction_check as C, rate_stream as R, local_motion as L
from rover_replay.clock import Stamp
from rover_replay.records import canonical, digest, natural, parse, seal


FORMAT = "synchronized-rates-1"
METHODS = ("average", "median", "mixed")
AXES = "forward-left-up"
UNITS = "ms-mps-radps"


def read(path):
    with Path(path).open("rb") as f:
        blob = f.read(1_048_577)
    if len(blob) > 1_048_576:
        raise ValueError("rate recording exceeds one MiB")
    return blob


def decode(blob):
    v = parse(blob)
    if (
        type(v) is not dict
        or set(v)
        != {"format", "origin", "axes", "units", "launch", "blocks", "readings"}
        or v["format"] != FORMAT
        or v["origin"] not in ("synthetic", "recorded")
        or v["axes"] != AXES
        or v["units"] != UNITS
        or type(v["launch"]) is not dict
        or type(v["readings"]) is not list
    ):
        raise ValueError("unrecognized rate recording")
    profile = R.Launch(**v["launch"])
    n = natural(v["blocks"], 1, L.MAX_BLOCKS)
    if len(v["readings"]) != R.ZERO + 1 + n * R.BLOCK:
        raise ValueError("incomplete capture")
    readings = []
    for row in v["readings"]:
        if (
            type(row) is not dict
            or type(row.get("taken")) is not dict
            or any(
                type(row.get(k)) is not list for k in ("channels", "rates", "request")
            )
        ):
            raise ValueError("rate packet shape")
        item = dict(row, taken=Stamp(**row["taken"]))
        for k in ("channels", "rates", "request"):
            item[k] = tuple(row[k])
        readings.append(R.Reading(**item))
    return v["origin"], profile, readings


def reduce_packets(samples):
    """Derive means independently of Stream for the direction and control tests."""
    v = np.array([(*x.rates, x.horizontal_yaw_rad_s) for x in samples], dtype=float)
    v = v[R.ZERO :] - v[: R.ZERO].mean(0)
    u = np.array([x.request for x in samples[R.ZERO + 1 :]], dtype=float)

    def reduce(a):
        return a.reshape(-1, R.BLOCK, a.shape[-1]).mean(1)

    return reduce(u), reduce(0.5 * (v[:-1] + v[1:]))


def review(blob):
    origin, p, sequence = decode(blob)
    audit = R.Stream(p)
    updates = []
    for i, packet in enumerate(sequence):
        result = audit.add(packet, now_ms=packet.received_ms)
        if result.fault:
            raise ValueError(f"receipt {i} {result.fault}")
        if i > R.ZERO and (i - R.ZERO) % R.BLOCK == 0:
            if (
                not result.current(p.key, packet.received_ms)
                or result.measured_ms != packet.taken.ms
            ):
                raise ValueError("incomplete rate estimate")
            updates.append(result)
    controls, rates = reduce_packets(sequence)
    reviewer = C.Monitor(p.layout)
    readers = {k: L.Reader(p.layout, k) for k in METHODS}
    values = []
    first = None
    for i, (u, w, z) in enumerate(
        zip(controls.tolist(), rates.tolist(), updates, strict=True)
    ):
        request = tuple(u)
        channels = tuple(w[:-1])
        health = reviewer.observe(i, request, channels)
        if first is None and health.conflict:
            first = z.measured_ms
        steps = {
            k: asdict(reader.feed(request, channels, w[-1]))
            for k, reader in readers.items()
        }
        if steps["mixed"] != asdict(z.motion):
            raise ValueError("stream and reduced blocks disagree")
        values.append(
            dict(
                taken_ms=z.measured_ms,
                checked_ms=z.checked_ms,
                block=i,
                evidence=asdict(health),
                request_mps=u,
                rates_radps=w[:-1],
                heading_radps=w[-1],
                observer=steps,
            )
        )
    return dict(
        format="rate-review-1",
        origin=origin,
        profile=L.PROFILE,
        launch=asdict(p),
        key=p.key,
        input_sha256=digest(blob),
        channels=list(L.LOCATIONS[p.layout]),
        first_direction_conflict_ms=first,
        evidence_scope="passive-diagnostic",
        blocks=values,
    )


def save(path, payload, verify):
    raw = canonical(payload) + b"\n"
    if verify:
        if path.read_bytes() != raw:
            raise ValueError("saved diagnostic changed")
    else:
        seal(path, raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    try:
        v = review(read(a.recording))
        key = save(a.report, v, a.verify)
        print(
            key,
            v["origin"],
            "first_direction_conflict_ms",
            v["first_direction_conflict_ms"],
        )
    except (
        ValueError,
        TypeError,
        OverflowError,
        KeyError,
        OSError,
        RecursionError,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
