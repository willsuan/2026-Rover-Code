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


def feedback(name, x, values):
    """Stamp a new speed only when both completed intervals were available."""
    rows = []
    for j in range(1, S.COUNT):
        i = 2 * j
        stamp = dict(ms=100 * i)
        if j >= values["calls"]:
            stamp["code"] = "H"
        else:
            stamp["after"] = float(x["motion"][i - 1, 0])
            if name == "weighted":
                age = int(x["age"][j])
                stamp.update(
                    before=float(x["prior"][i - 1, 0]),
                    code=values["status"][j - 1],
                    age_ms=age * 100 if age >= 0 else None,
                    correction=series(x["delta"][j - 1]),
                )
        rows.append(stamp)
    return rows


def example(repo, bank, item, *, full=False):
    config = repo.recipe
    part = config["part"]
    index = item["index"]
    row, raw = next(repo.read(index=index))
    velocity = config["format"] == "precision-velocity-1"
    if velocity:
        from .velocity import score

        table, _, _ = score.trial(config, bank, row, raw)
    else:
        table, _, _ = audit.trial(config, bank, row, raw)
    c, *_ = simulate.scenario(
        config["seed"],
        "combined" if part == "repeat" else part,
        row.get("source", index),
        bank,
    )
    base = dict(
        part=part,
        index=index,
        seed=config["seed"],
        roles=item["roles"],
        study="velocity" if velocity else "position",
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
    for name in ("weighted", "precision") if velocity else PAIR:
        i = config["arms"].index(name)
        x = {k: v[i] for k, v in raw.items()}
        summary = track(name, x, table[name])
        if velocity:
            summary["feedback"] = feedback(name, x, table[name])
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
    outage = ""
    if data.get("study") == "hybrid":
        outage = (Path(__file__).parent / "hybrid" / "outage.js").read_text(
            encoding="utf-8"
        )
    template = template.replace("/*__OUTAGE_VIEW__*/", outage)
    payload = canonical(data).decode("ascii").replace("<", "\\u003c")
    return template.replace(marker, payload).encode("utf-8")


def overview(doc, velocity):
    """Keep selected cases in the context of both native controls and every decline."""
    section = doc["pooled"] if velocity else doc["panels"]["combined"]
    order = (
        ("weighted", "precision", "direct", "targeted_native", "incumbent")
        if velocity
        else reader.ARMS
    )
    return dict(
        n=section["requests"],
        starts=section["started"],
        advance=doc["decision"]["followup_simulation_only"],
        interval=doc["decision"]["primary"]["interval95"],
        arms=[
            dict(
                id=k,
                **{
                    field: section["arms"][k][field]
                    for field in ("success", "strike", "held_after_start", "unsettled")
                },
            )
            for k in order
        ],
    )


def release(
    source, evidence, out, *, pilot=False, full=False, verify=False, velocity=False
):
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    if velocity:
        from .velocity import ledger as record, archive as capture
    else:
        record, capture = ledger, archive
    key = record.verify(evidence, pilot)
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

    if velocity:
        choices = {
            k: [x for x in doc["examples"] if x["part"] == k]
            for k in ("combined", "repeat")
        }
    else:
        choices = {k: doc["examples"][k] for k in ("combined", "glare", "blind")}
    for part, selected in choices.items():
        repo = capture.source(source, part, bank, pilot)
        if repo.inventory()[1] != doc["origin"]["manifests"][part]:
            raise ValueError("viewed a different panel")
        for item in selected:
            case, links = example(repo, bank, item, full=full)
            cases.append(case)
            if full:
                name = f"{part}-{case['index']:03}.json"
                put(name, canonical(links) + b"\n")
    if not cases:
        raise ValueError("no paired departures available for review")
    public = dict(
        source=key,
        scope="synthetic",
        pilot=pilot,
        cases=cases,
        study=cases[0]["study"],
        overview=overview(doc, velocity),
    )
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
    parser.add_argument("--velocity", action="store_true")
    print(release(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
