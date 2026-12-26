"""Publish error and support statistics in coarse travel bins, with no positions."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
from pathlib import Path

import numpy as np

from rover_replay.records import parse
from ..trails import timing, record, measure
from . import angles, observations, study


def bins(gps):
    arc = np.r_[0.0, np.linalg.norm(np.diff(gps, axis=0), axis=1).cumsum()]
    if len(arc) < 2 or arc[-1] < 25.0:
        raise ValueError("insufficient travel")
    # Fold the last partial block into the preceding one. No short tail.
    edges = np.arange(0.0, arc[-1] - 25.0 + 1e-9, 25.0)
    labels = np.searchsorted(edges, arc, side="right") - 1
    return labels, np.r_[edges, arc[-1]]


def errors(rows, initial, gps):
    chain = measure.Chain.from_rows(rows)
    if chain.xyz.shape != gps.shape or np.any(chain.segments):
        raise ValueError("needs complete common travel")
    diff = chain.xyz @ initial.T - gps
    return np.linalg.norm(diff[:, :2], axis=1)


def summaries(initial, gps, original, corrected, events, family, info):
    labels, edges = bins(gps)
    before, after = [errors(x, initial, gps) for x in (original, corrected)]
    observations.validate(original, events)
    reasons = Counter()
    support = [[] for _ in edges[1:]]
    for event in events:
        change = angles.adjust(event, family)
        reasons[change.reason] += 1
        support[labels[event["end"]]].append(
            (event["info"]["tracked"], change.omega is not None)
        )
    if dict(reasons) != info["causes"]:
        raise ValueError("changed decisions")
    for i, group in enumerate(support):
        where = labels == i
        if where.sum() < 20:
            raise ValueError("small block")
        row = dict(
            start_travel_m=float(edges[i]),
            end_travel_m=float(edges[i + 1]),
            observations=int(where.sum()),
            opportunities=len(group),
            applied=sum(int(ok) for _, ok in group),
            median_tracks=float(np.median([count for count, _ in group]))
            if group
            else None,
        )
        for name, error in (("stock", before), ("joint", after)):
            values = error[where]
            row[f"{name}_rms_xy_m"] = float(np.sqrt(np.mean(values**2)))
            row[f"{name}_p95_xy_m"] = float(np.percentile(values, 95))
        yield row


def export(root, prior, folder, out, selection, *, verify=False):
    timing.preflight()
    fixed, histories, key = study.gather(
        root, prior, folder, "eval", selection, verify=True
    )
    study.score(root, folder, "eval", fixed, histories, key, verify=True)
    name = fixed["selection"]["primary"]
    if name != "joint":
        raise ValueError("expected Joint evaluation")
    manifest = parse((folder / "eval-forecasts.json").read_bytes())
    matches, _ = observations.gather(root, prior, folder, "eval", selection=selection)
    target = io.StringIO(newline="")
    writer = None
    for (n, v), series in histories.items():
        initial, gps = record.route(n).reference(root)
        events = matches[n, v][1]
        info = manifest["cases"][f"{n:02d}-{v}"]["updates"][name]
        for item in summaries(
            initial, gps, series["stock"], series[name], events, name, info
        ):
            row = dict(section=n, view=v, **item)
            if writer is None:
                writer = csv.DictWriter(
                    target, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(
                {k: round(x, 6) if type(x) is float else x for k, x in row.items()}
            )
    return record.write(out, target.getvalue().encode(), verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--selection", required=True)
    p.add_argument("--verify", action="store_true")
    print(export(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
