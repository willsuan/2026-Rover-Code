"""Retrospective display of all fully missed strikes in the first position study."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_replay.records import digest, parse, seal
from . import ledger as L

CSV = "missed.csv"
SVG = "missed.svg"
HEADER = (
    "panel",
    "index",
    "policy",
    "start_ms",
    *(f"t{k}_n" for k in range(0, 20, 2)),
    "endpoint_n",
)


def cases(panels):
    return {
        (part, i, arm): z
        for part, rows in panels.items()
        for i, trial in enumerate(rows)
        for arm, z in trial.items()
        if z["missed"]
    }


def capture(archive_root, source, targets):
    import cv2
    from study_io import opencv
    from . import archive

    opencv.serial()
    cv2.setRNGSeed(30)
    bank = archive.S.setup(True)
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEADER)
    loaded = None
    for part, index, arm in targets:
        if loaded != (part, index):
            stream = archive.source(archive_root, part, bank)
            if stream.inventory()[1] != source["origin"]["manifests"][part]:
                raise ValueError("changed impact source")
            _, x = next(stream.read(index=index))
            loaded = (part, index)
        values = x["peak"][L.ARMS.index(arm)]
        for k in np.flatnonzero((values > 1).any(1)):
            writer.writerow([part, index, arm, 20 * k, *values[k].tolist()])
    return text.getvalue().encode("ascii")


def read(data, targets):
    lines = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(lines, ())) != HEADER:
        raise ValueError("different force clocks")
    rows = {}
    for part, i, arm, when, *raw in lines:
        key = (part, int(i), arm)
        f = np.array(raw, float)
        start = int(when)
        if (
            key not in targets
            or f.shape != (11,)
            or not np.isfinite(f).all()
            or start % 20
            or not 0 <= start < 8200
            or f.min() < 0
            or f.max() <= 1
            or f[-1] > 1
        ):
            raise ValueError("different impact window")
        windows = rows.setdefault(key, [])
        if windows and start <= windows[-1][0]:
            raise ValueError("unordered impacts")
        windows.append((start, f))
    if list(rows) != list(targets):
        raise ValueError("missing or extra strike")
    for key, items in rows.items():
        t, f = items[0]
        original = targets[key]
        if (
            t + 2 * int(np.flatnonzero(f > 1)[0]) != original["first_ms"]
            or float(L.encode("peak_n", max(float(z.max()) for _, z in items)))
            != original["peak_n"]
        ):
            raise ValueError("changed contact timing or force")
    return rows


def plot(rows):
    """Every displayed cell is an observed simulation value, without interpolation."""
    height = 166 + sum(32 * len(stack) + 9 for stack in rows.values())
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img">',
        "<title>Non-tire contacts missed by the endpoint check</title>",
        "<desc>Each line is one 20 ms interval. Only the final column is sampled by the simulated latch.</desc>",
        f'<rect width="1000" height="{height}" fill="#f6faf9"/>',
        '<g font-family="system-ui,sans-serif" fill="#12313d">',
    ]

    def label(x, y, content, *, size=14, shade="#12313d", align="start", bold=500):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{shade}" font-size="{size}" font-weight="{bold}">{content}</text>'
        )

    label(22, 33, "Contact between checks", size=23, bold=720)
    label(
        22,
        57,
        "Each row is a 20 ms interval. The simulated latch sees only the last column. Values are normal forces in newtons.",
    )
    label(22, 97, "Request", bold=700)
    label(166, 97, "Policy", bold=700)
    label(332, 97, "Start", align="end", bold=700)
    for i in range(11):
        final = i == 10
        label(
            373 + 58 * i,
            97,
            "+20 ms" if final else f"+{2 * i}",
            align="middle",
            bold=700,
            shade="#006961" if final else "#3d5865",
        )
    y = 112
    for (part, i, arm), items in rows.items():
        for j, (start, values) in enumerate(items):
            if j == 0:
                label(22, y + 20, f"{part.title()} / {i}", bold=650)
                label(166, y + 20, arm.replace("_", " ").capitalize(), size=13)
            label(332, y + 20, f"{start / 1000:.3f} s", align="end")
            for k, value in enumerate(values):
                final = k == 10
                x = 373 + 58 * k
                bg = (
                    "#cbebe3"
                    if final
                    else "#e9efef"
                    if value <= 1
                    else "#a6401b"
                    if value >= 100
                    else "#fac890"
                )
                color = (
                    "white"
                    if value >= 100
                    else "#152d38"
                    if value > 1
                    else "#006158"
                    if final
                    else "#657e87"
                )
                svg.append(
                    f'<rect x="{x - 28}" y="{y}" width="56" height="30" rx="3" fill="{bg}"/>'
                )
                label(
                    x,
                    y + 20,
                    "0" if value == 0 else f"{value:.1f}",
                    align="middle",
                    shade=color,
                    bold=700 if final or value > 1 else 400,
                )
            y += 32
        y += 9
    label(
        22,
        y + 20,
        "Orange marks readings above 1 N. The ten substeps use the clock offsets above in milliseconds. The last cell is an extra solve.",
        size=13,
    )
    label(
        22,
        y + 41,
        "Synthetic position study · All intervals above threshold on drives with no sampled detection · Rounded to 0.1 N",
        size=13,
        shade="#465e6c",
    )
    return ("".join(svg) + "</g></svg>\n").encode("utf-8")


def release(evidence, *, archive=None, verify=False):
    source = parse((evidence / L.JSON).read_bytes())
    blob = (evidence / L.CSV).read_bytes()
    if source["csv"] != digest(blob):
        raise ValueError("changed position release")
    target = cases(L.read(blob))
    data = (
        (evidence / CSV).read_bytes()
        if archive is None
        else capture(archive, source, target)
    )
    picture = plot(read(data, target))
    for name, content in ((CSV, data), (SVG, picture)):
        if verify or archive is None:
            if (evidence / name).read_bytes() != content:
                raise ValueError("different force review")
        else:
            seal(evidence / name, content)
    return digest(picture)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--verify", action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
