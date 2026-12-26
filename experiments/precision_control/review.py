"""Export measured paired paths for offline inspection without a server."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv

from . import archive, audit, ledger, reader, simulate
from .simulate import S

PAIR = ("precision", "targeted")


def series(values):
    return np.round(values, 6).tolist()


def channel(bits):
    return "".join("1" if t else "0" for t in bits)


def track(name, x, z):
    if z["declined"]:
        raise ValueError("a declined request has no motion observations")
    return dict(
        id=name,
        actual=series(x["poses"][:: S.BLOCK]),
        estimate=series(x["estimate"]),
        received=channel(x["received"]),
        support="0" + channel(x["supported"]),
        outcome={
            k: z[k]
            for k in (
                "success",
                "strike",
                "reason",
                "hold_ms",
                "first_ms",
                "observed_ms",
                "peak_n",
                "geometry",
                "end_m",
                "end_yaw_rad",
                "end_speed_mps",
                "end_turn_radps",
                "unsettled",
                "calls",
                "delivered",
                "supported",
            )
        },
    )


def articulated(c, row, x, summary):
    """Re-run the exact request sequence with a second solver recorder."""
    from drive_review import export
    from stop_replay.recorder import Recorder

    rig = Recorder(c.ground, S.Motor(**c.motor))
    log = rig.simulate(x["commands"])
    recorded = (
        (x["poses"], log.trace.pose),
        (x["end_twist"], log.trace.twist[-10:]),
        (x["tilt"], log.trace.tilt),
        (x["peak"], log.contact.peak),
    )
    if not all(np.array_equal(a, b) for a, b in recorded):
        raise ValueError("articulated simulation differs from the stored trace")
    entry = export.package(
        rig.model, log, log.key, summary["id"], x["intended"][:: S.BLOCK, :2]
    )
    trip = summary["outcome"]
    if any(
        entry["contact"][k] != trip[k]
        for k in ("first_ms", "observed_ms", "peak_n", "geometry")
    ):
        raise ValueError("force record changed")
    entry.update(
        hold=trip["hold_ms"],
        track=summary,
        images=row["views"][summary["id"]],
        fingerprint=row["arms"][summary["id"]]["fingerprint"],
    )
    return export.fixture(rig.model), entry


def example(repo, bank, item, *, full=False):
    config = repo.recipe
    part = config["part"]
    index = item["index"]
    row, raw = next(repo.read(index=index))
    table, _, _ = audit.trial(config, bank, row, raw)
    c, *_ = simulate.scenario(config["seed"], part, index, bank)
    base = dict(
        part=part,
        index=index,
        seed=config["seed"],
        roles=item["roles"],
        scope="synthetic",
        source=repo.inventory()[1],
        lost=row["lost"],
        period_ms=100,
        terrain=[asdict(p) for p in c.ground.patches],
        plan=series(raw["intended"][0, :: S.BLOCK]),
    )
    compact = []
    complete = []
    fixture = None
    for name in PAIR:
        i = reader.ARMS.index(name)
        x = {k: v[i] for k, v in raw.items()}
        summary = track(name, x, table[name])
        compact.append(summary)
        if full:
            model, entry = articulated(c, row, x, summary)
            if fixture is not None and fixture != model:
                raise ValueError("different vehicle geometry")
            fixture = model
            complete.append(entry)
    scene = dict(base, format="precision-control-review-1", runs=compact)
    if full:
        links = dict(
            base,
            format="precision-control-poses-1",
            fixture=fixture,
            runs=complete,
            link_period_ms=20,
        )
    else:
        links = None
    return scene, links


def page(data):
    template = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
    marker = "__MEASUREMENTS__"
    if template.count(marker) != 1:
        raise ValueError("interactive review template")
    payload = canonical(data).decode("ascii").replace("<", "\\u003c")
    return template.replace(marker, payload).encode("utf-8")


def release(source, evidence, out, *, pilot=False, full=False, verify=False):
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    key = ledger.verify(evidence, pilot)
    doc = parse((evidence / ledger.JSON).read_bytes())
    cases = []
    hashes = {}

    def put(filename, blob):
        dest = out / filename
        if verify:
            if dest.read_bytes() != blob:
                raise ValueError("changed paired view " + filename)
        else:
            seal(dest, blob)
        hashes[filename] = digest(blob)

    for part in ("combined", "glare", "blind"):
        repo = archive.source(source, part, bank, pilot)
        if repo.inventory()[1] != doc["origin"]["manifests"][part]:
            raise ValueError("viewed a different panel")
        for item in doc["examples"][part]:
            case, links = example(repo, bank, item, full=full)
            cases.append(case)
            if full:
                name = f"{part}-{case['index']:03}.json"
                put(name, canonical(links) + b"\n")
    if not cases:
        raise ValueError("no paired departures available for review")
    public = dict(source=key, scope="synthetic", pilot=pilot, cases=cases)
    put("review.html", page(public))
    if full:
        put("tracks.json", canonical(public) + b"\n")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "evidence", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    print(release(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
