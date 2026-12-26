"""Explain terminal disagreements without changing the registered outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from rover_replay.records import digest, parse, canonical, seal

from . import ledger as first
from .velocity import ledger as second
from .hybrid import ledger as final

STUDIES = {
    "position": (first, "targeted"),
    "velocity": (second, "precision"),
    "hybrid": (final, "incumbent"),
}
KEYS = ("refused", "strike", "hold", "settling", "heading", "distance", "arrival")
RADII = tuple(range(0, 161, 5))
ROUNDING_M = 0.0000005
JSON = "boundary.json"
SVG = "boundary.svg"


def stage(row):
    tests = (
        row["declined"],
        row["strike"],
        row["held_after_start"],
        row["unsettled"],
        row["end_yaw_rad"] > 0.08,
        row["end_m"] > 0.08,
        True,
    )
    key = KEYS[tests.index(True)]
    if (key == "arrival") != row["success"]:
        raise ValueError("classification changed an arrival")
    return key


def qualifies(row, mm, *, certain):
    """Retain all other criteria. Protect rounding at descriptive radii."""
    if mm == 80:
        return row["success"]
    if stage(row) not in ("arrival", "distance"):
        return False
    bound = row["end_m"] + (ROUNDING_M if certain else -ROUNDING_M)
    return bound <= mm / 1000


def counts(rows, arm, curves):
    entries = [row[arm] for row in rows]
    reasons = Counter(stage(row) for row in entries)
    out = {key: reasons[key] for key in KEYS}
    if curves:
        eligible = [r for r in entries if stage(r) in ("arrival", "distance")]
        for label, secure in (("lower", True), ("upper", False)):
            out[label] = [
                sum(qualifies(r, mm, certain=secure) for r in eligible) for mm in RADII
            ]
    return out


def difference(rows, winner, loser):
    pairs = [
        (trial[winner], trial[loser])
        for trial in rows
        if trial[winner]["success"] and not trial[loser]["success"]
    ]
    reasons = Counter(stage(r) for _, r in pairs)

    def stable(certain):
        return sum(
            qualifies(a, 60, certain=certain)
            and not qualifies(b, 100, certain=not certain)
            for a, b in pairs
        )

    return dict(
        n=len(pairs),
        failures={k: reasons[k] for k in KEYS[:-1]},
        same_winner_lower=stable(True),
        same_winner_upper=stable(False),
    )


def summary(rows, arms, *, curves=False):
    candidate = arms[0]
    return dict(
        requests=len(rows),
        policies={arm: counts(rows, arm, curves) for arm in arms},
        contrasts={
            arm: dict(
                gains=difference(rows, candidate, arm),
                losses=difference(rows, arm, candidate),
            )
            for arm in arms[1:]
        },
    )


def report(study, source):
    reader, reference = STUDIES[study]
    payload = (source / first.JSON).read_bytes()
    outcomes = (source / first.CSV).read_bytes()
    doc = parse(payload)
    if doc["pilot"] or doc["csv"] != digest(outcomes) or doc["scope"] != "synthetic":
        raise ValueError("different source rows")
    rows = reader.read(outcomes)
    arms = reader.ARMS
    panels = {k: summary(v, arms) for k, v in rows.items()}
    for k, values in panels.items():
        original = doc["panels"][k]
        for arm, z in values["policies"].items():
            if z["arrival"] != original["arms"][arm]["success"]:
                raise ValueError("different original counts")
        for arm, paired in values["contrasts"].items():
            contrast = original[arms[0] + "_minus"][arm]
            if any(paired[v]["n"] != len(contrast[v]) for v in ("gains", "losses")):
                raise ValueError("different original disagreements")
    primary = summary(rows["combined"] + rows.get("repeat", []), arms, curves=True)
    if (
        len(rows["combined"]) + len(rows.get("repeat", []))
        != doc.get("pooled", doc["panels"]["combined"])["requests"]
    ):
        raise ValueError("different assigned requests")
    return dict(
        format="precision-control-boundaries-1",
        scope="synthetic",
        supplementary=True,
        comparison=digest(payload),
        csv=digest(outcomes),
        design=digest(Path(__file__).with_name("BOUNDARIES.md").read_bytes()),
        study=study,
        arms=arms,
        reference=reference,
        order=KEYS,
        radii_mm=RADII,
        same_winner_radius_mm=[60, 100],
        primary=primary,
        panels=panels,
    )


def plot(doc):
    """Compact SVG. Only the original 80 mm marker carries decision authority."""
    arm, ref = doc["arms"][0], doc["reference"]
    primary = doc["primary"]
    n = primary["requests"]
    scores = primary["policies"]
    pairs = primary["contrasts"][ref]
    ink = "#102f3b"
    muted = "#466069"
    teal = "#006963"
    navy = "#375893"
    rust = "#ab5118"
    names = {k: k.title() for k in doc["arms"]}
    names["targeted_native"] = "Targeted native"
    shown = list(dict.fromkeys((arm, ref, "incumbent")))
    colors = dict(zip(shown, (teal, navy, rust)))
    height = 547 + len(scores) * 29
    head = "How much does the 80 mm limit matter?"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" width="1080" height="{height}" font-family="Arial,sans-serif" role="img" aria-labelledby="title desc">',
        f'<title id="title">{head}</title>',
        f'<desc id="desc">Distance sensitivity on {n} simulated requests and one terminal label for every policy and road. See the adjacent JSON for all values.</desc>',
        '<rect width="100%" height="100%" fill="#f7faf9"/>',
    ]

    def label(x, y, value, size=14, fill=ink, anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-size="{size}" font-weight="{weight}">{value}</text>'
        )

    def line(x, y, a, b, color, w=1):
        parts.append(
            f'<path d="M{x} {y} L{a} {b}" stroke="{color}" stroke-width="{w}"/>'
        )

    label(
        30,
        30,
        "CU ROVER  /  SIMULATION  /  " + doc["study"].upper(),
        13,
        teal,
        weight=700,
    )
    label(30, 68, head, 31, weight=700)
    label(
        30,
        95,
        f"All {n} combined requests. Only the distance limit varies. Other arrival criteria stay fixed.",
        16,
        muted,
    )
    for j, name in enumerate(shown):
        x = 68 + 190 * j
        line(x, 127, x + 27, 127, colors[name], 4)
        label(x + 35, 132, names[name], 15, colors[name], weight=700)

    label(660, 132, "Arrival rate", 14, muted, "end", 700)
    left = 68

    def x(r):
        return left + r * 3.7

    def y(pct):
        return 363 - 1.99 * pct

    parts.append(
        f'<rect x="{x(60)}" y="{y(100)}" width="148" height="199" fill="#e4efed"/>'
    )
    for j in range(0, 101, 20):
        label(left - 10, y(j) + 5, f"{j}%", 13, muted, "end")
        line(left, y(j), x(160), y(j), "#d4e1df")
    for r in range(0, 161, 20):
        label(
            x(r),
            385,
            r,
            14,
            ink if r == 80 else muted,
            "middle",
            700 if r == 80 else 400,
        )
    label(x(80), 409, "Distance limit in millimetres", 14, muted, "middle")
    line(x(80), y(100), x(80), y(0), "#819896", 1.4)
    for name in reversed(shown):
        series = scores[name]["lower"]
        path = " ".join(
            f"{x(r):.1f},{y(100 * v / n):.2f}"
            for r, v in zip(RADII, series, strict=True)
        )
        color = colors[name]
        parts.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3.2"/>'
        )
        row = scores[name]["arrival"]
        parts.append(
            f'<circle cx="{x(80)}" cy="{y(row * 100 / n):.2f}" r="5.3" fill="{color}" stroke="white" stroke-width="1.7"/>'
        )
    label(711, 133, "Same winner from 60 to 100 mm", 18, weight=700)
    label(711, 158, names[arm] + " compared with " + names[ref], 15, muted)
    for j, key in enumerate(("gains", "losses")):
        item = pairs[key]
        label(
            711 + 166 * j,
            198,
            f"{item['same_winner_lower']} of {item['n']}",
            24,
            colors[(arm, ref)[j]],
            weight=700,
        )
        label(711 + 166 * j, 221, key + " at 80 mm", 14, muted)
    label(711, 259, "Arrivals at selected limits", 16, weight=700)
    for i, r in enumerate((60, 80, 100)):
        label(884 + 75 * i, 286, f"{r} mm", 14, muted, "end")
    for j, name in enumerate(shown):
        yy = 311 + j * 24
        label(711, yy, names[name], 15, colors[name], weight=700)
        for i, r in enumerate((60, 80, 100)):
            label(
                884 + 75 * i,
                yy,
                scores[name]["lower"][RADII.index(r)],
                15,
                ink,
                "end",
                700 if r == 80 else 400,
            )
    label(711, 385, "Other radii use conservative rounding.", 13, muted)
    label(711, 405, "Only 80 mm counts toward the decision.", 13, muted)
    line(30, 428, 1050, 428, "#b1c6c3")
    label(30, 457, "One label per request at 80 mm", 19, weight=700)
    label(
        30,
        481,
        "Read from left to right. Count the first failed check only. Distance is the only failure in its column.",
        14,
        muted,
    )
    labels = (
        "Refused",
        "Strike",
        "Other hold",
        "Unsettled",
        "Heading",
        "Distance",
        "Arrived",
    )
    label(36, 509, "Policy", 14, muted, weight=700)
    for j, name in enumerate(labels):
        label(287 + j * 124, 509, name, 14, muted, "end", 700)
    for i, key in enumerate(doc["arms"]):
        yy = 536 + i * 29
        if i % 2 == 0:
            parts.append(
                f'<rect x="30" y="{yy - 20}" height="28" width="1020" fill="#eaf2f0"/>'
            )
        label(
            36,
            yy,
            names[key],
            15,
            colors.get(key, ink),
            weight=700 if key in colors else 400,
        )
        for j, name in enumerate(KEYS):
            label(
                287 + j * 124,
                yy,
                scores[key][name],
                15,
                ink,
                "end",
                700 if name == "arrival" else 400,
            )
    parts.append("</svg>")
    return ("\n".join(parts) + "\n").encode()


def release(study, source=None, write=None):
    source = source or STUDIES[study][0].HERE
    data = report(study, source)
    outputs = {JSON: canonical(data) + b"\n", SVG: plot(data)}
    for key, value in outputs.items():
        if write is None:
            if (source / key).read_bytes() != value:
                raise ValueError("changed sensitivity summary")
        else:
            seal(write / key, value)
    return {key: digest(value) for key, value in outputs.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("--source", type=Path)
    p.add_argument("--write", type=Path)
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
