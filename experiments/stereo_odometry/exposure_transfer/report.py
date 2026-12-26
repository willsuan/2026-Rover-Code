"""Export only aggregate results after verifying the complete scored streams."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from rover_replay.records import digest, parse, seal
from . import faults, reader, score

NAMES = dict(
    raw="Raw",
    uniform="Uniform",
    clahe="CLAHE",
    local="Local",
    switch="Switch",
    adaptive="Adaptive",
)
TITLES = dict(
    original="Recorded", glare="Glare", asymmetric="Unequal exposure", veil="Veil"
)


def mm(value):
    return f"{1000 * value:.2f}"


def triplet(stats):
    return (
        ("", "", "")
        if not stats
        else tuple(mm(stats[k]) for k in ("median", "p95", "max"))
    )


def tables(report):
    if report["format"] != "radiometry-audit-1" or set(report["sections"]) != {
        str(i) for i in faults.EVALUATE
    }:
        raise ValueError("expected the two evaluated sections")
    spans, trials = StringIO(), StringIO()
    a = csv.writer(spans, lineterminator="\n")
    b = csv.writer(trials, lineterminator="\n")
    a.writerow(
        (
            "section",
            "condition",
            "reader",
            "span_m",
            "possible",
            "supported",
            "within_100_mm",
            "median_mm",
            "p95_mm",
            "worst_mm",
            "common",
            "common_median_mm",
            "common_p95_mm",
            "common_worst_mm",
            "paired_with_adaptive",
            "reader_paired_median_mm",
            "reader_paired_p95_mm",
            "reader_paired_worst_mm",
            "adaptive_paired_median_mm",
            "adaptive_paired_p95_mm",
            "adaptive_paired_worst_mm",
            "improved_with_adaptive",
            "worse_with_adaptive",
            "newly_within_100_mm",
            "no_longer_within_100_mm",
        )
    )
    b.writerow(
        (
            "section",
            "condition",
            "reader",
            "pairs",
            "original",
            "uniform",
            "clahe",
            "local",
            "detail",
            "unusable",
            "intervals",
            "accepted",
            "lost_from_raw",
            "gained_over_raw",
            "longest_chain",
            "attempts",
            "replaced",
            "launch_intervals",
            "launch_travel_m",
            "launch_complete",
            "launch_horizontal_m",
            "launch_3d_m",
            "common_intervals",
            "common_travel_m",
            "common_horizontal_m",
            "common_3d_m",
            "step_median_mm",
            "step_p95_mm",
            "step_worst_mm",
            "step_over_200_mm",
            "step_over_1_m",
            "new_over_1_m",
        )
    )
    for section in faults.EVALUATE:
        for v in faults.VIEWS:
            result = report["sections"][str(section)]["views"][v]
            prefix = result["common_prefix"]
            for m in reader.METHODS:
                for distance in score.DISTANCES:
                    window = result["windows"][str(distance)]
                    row = window["readers"][m]
                    paired = row["matched_with_adaptive_m"]
                    a.writerow(
                        (
                            section,
                            v,
                            m,
                            distance,
                            window["possible"],
                            row["supported"],
                            row["success"],
                            *triplet(row["supported_m"]),
                            window["common"],
                            *triplet(row["common_m"]),
                            paired["n"] if paired else 0,
                            *triplet(paired),
                            *triplet(row["adaptive_matched_m"]),
                            row["improved_on_matched"],
                            row["worse_on_matched"],
                            row["newly_good"],
                            row["no_longer_good"],
                        )
                    )
                trial = result["readers"][m]
                first = prefix["error"][m]
                b.writerow(
                    (
                        section,
                        v,
                        m,
                        result["intervals"] + 1,
                        *(
                            trial["states"].get(k, 0)
                            for k in (
                                "original",
                                "uniform",
                                "clahe",
                                "local",
                                "detail",
                                "unusable",
                            )
                        ),
                        result["intervals"],
                        trial["accepted"],
                        trial["lost_from_raw"],
                        trial["gained_over_raw"],
                        trial["longest"],
                        trial["attempts"],
                        trial["replaced"],
                        trial["launch_intervals"],
                        round(trial["launch_m"], 3),
                        int(trial["complete"]),
                        round(trial["launch_horizontal_m"], 4),
                        round(trial["launch_error_m"], 4),
                        prefix["intervals"],
                        round(prefix["travel_m"], 3),
                        round(first["horizontal_m"], 4),
                        round(first["spatial_m"], 4),
                        *triplet(trial["step_m"]),
                        trial["step_over_200mm"],
                        trial["step_over_1m"],
                        trial["new_over_1m"],
                    )
                )
    return {
        "windows.csv": spans.getvalue().encode("ascii"),
        "transitions.csv": trials.getvalue().encode("ascii"),
    }


def chart(report):
    # Fixed axis and numeric labels. No coordinates, image features or
    # per-frame measurements are serialized into the figure.
    w, h = 1080, 1080
    src = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="heading description">',
        '<title id="heading">Stereo distance measurements within 100 mm</title>',
        '<desc id="description">Percentage of possible ten metre windows with continuous measurements and absolute chord error within 100 mm, for each method. Only original uses untouched imagery.</desc>',
        '<rect width="1080" height="1080" fill="#10171e"/>',
        '<g font-family="system-ui, sans-serif" fill="#f1f3f5">',
    ]

    def label(x, y, text, size=16, colour="#f1f3f5", align="start", weight=450):
        src.append(
            f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}" text-anchor="{align}" font-weight="{weight}">{text}</text>'
        )

    muted = "#adbcc9"
    amber = "#f4c573"
    teal = "#76d6c6"
    label(38, 46, "Distance accuracy after 10 m of travel", 32, weight=670)
    label(
        40,
        80,
        "Devon Island pushcart  /  Share of windows within 100 mm of the surveyed 3D chord",
        18,
        muted,
    )
    for col, section in enumerate(faults.EVALUATE):
        x = 36 + col * 514
        block = report["sections"][str(section)]["views"]
        possible = block["original"]["windows"]["10"]["possible"]
        label(x + 2, 129, f"Section {section}", 23, weight=620)
        label(x + 476, 129, f"{possible:,} overlapping windows", 16, muted, "end")
        for index, v in enumerate(faults.VIEWS):
            y = 151 + index * 207
            src.append(
                f'<rect x="{x}" y="{y}" width="492" height="197" rx="9" fill="#1c262f"/>'
            )
            label(x + 16, y + 29, TITLES[v], 18, weight=640)
            label(
                x + 476,
                y + 29,
                "Original" if index == 0 else "Artificial",
                14,
                muted,
                "end",
            )
            panel = block[v]["windows"]["10"]
            if panel["possible"] != possible or possible <= 0:
                raise ValueError("mismatched chart denominator")
            for j, m in enumerate(reader.METHODS):
                amount = panel["readers"][m]["success"]
                if not 0 <= amount <= possible:
                    raise ValueError("invalid chart count")
                fraction = amount / possible
                colour = {"raw": amber, "adaptive": teal}.get(m, muted)
                by = y + 54 + 25 * j
                label(x + 16, by + 3, NAMES[m], 15, colour)
                for length, ink in (
                    (309, "#35404c"),
                    (round(309 * fraction, 3), colour),
                ):
                    src.append(
                        f'<rect x="{x + 105}" y="{by - 7}" width="{length}" height="9" rx="2" fill="{ink}"/>'
                    )
                label(x + 476, by + 3, f"{100 * fraction:.1f}%", 15, colour, "end", 600)
    label(
        38,
        1016,
        "Each bar runs from 0 to 100%. A lost interval makes every window crossing it unsuccessful.",
        16,
        muted,
    )
    label(
        38,
        1046,
        "The score compares 3D endpoint separation. It does not measure heading or certify navigation.",
        16,
        muted,
    )
    return ("\n".join(src + ["</g>", "</svg>", ""])).encode("utf8")


def export(root, references, folder, out, *, verify=False):
    key = score.run(root, references, folder, "eval", verify=True)
    blob = (folder / "eval-summary.json").read_bytes()
    if digest(blob) != key:
        raise ValueError("changed transfer summary")
    report = parse(blob)
    data = tables(report) | {"overview.svg": chart(report)}
    keys = {}
    for filename, value in data.items():
        dest = out / filename
        if verify:
            if dest.read_bytes() != value:
                raise ValueError("changed transfer table")
        else:
            seal(dest, value)
        keys[filename] = digest(value)
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "references", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
