"""Post-hoc direction and shape checks, independent of the original decision gates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical
from .. import audit
from . import measure, record


def components(estimate, truth):
    """Signed along and left relative to the horizontal start-to-end chord."""
    d = truth[:2]
    length = float(np.linalg.norm(d))
    error = estimate - truth
    result = dict(
        horizontal_m=float(np.linalg.norm(error[:2])),
        up_m=float(error[2]),
        chord_m=length,
    )
    if length < 0.5:
        return dict(result, along_m=None, left_m=None, bearing_deg=None)
    u = d / length
    left = np.array([-u[1], u[0]])
    bearing = None
    if np.linalg.norm(estimate[:2]) >= 0.5:
        bearing = float(np.rad2deg(np.arctan2(left @ estimate[:2], u @ estimate[:2])))
    return dict(
        result,
        along_m=float(u @ error[:2]),
        left_m=float(left @ error[:2]),
        bearing_deg=bearing,
    )


def launch(travel, gps, chains, initial):
    common = np.logical_and.reduce([v.segments == 0 for v in chains.values()])
    n = int(common.sum())
    out = {}
    for name, track in chains.items():
        end = track.xyz[n - 1] @ initial.T
        out[name] = components(end, gps[n - 1])
    return dict(
        steps=n - 1,
        travel_m=float(travel[n - 1]),
        complete=n == len(gps),
        estimates=out,
    )


def turn(x, a, b, c):
    first = x[b] - x[a]
    second = x[c] - x[b]
    valid = (np.linalg.norm(first, axis=1) > 0.5) & (
        np.linalg.norm(second, axis=1) > 0.5
    )
    # Unsigned 3D angle is invariant to the orientation of the local chain.
    sine = np.linalg.norm(np.cross(first, second), axis=1)
    cosine = np.einsum("ij,ij->i", first, second)
    return np.where(valid, np.rad2deg(np.arctan2(sine, cosine)), np.nan)


def bends(travel, gps, chains, meters):
    """Two adjacent legs, each at least the specified path length."""
    advance = np.searchsorted(travel, travel + meters)
    i = np.flatnonzero(advance < len(travel))
    i = i[advance[advance[i]] < len(travel)]
    j = advance[i]
    k = advance[j]
    reference = turn(gps, i, j, k)
    values = {name: turn(v.xyz, i, j, k) for name, v in chains.items()}
    keep = np.isfinite(reference)
    for name, track in chains.items():
        keep &= (track.segments[i] == track.segments[k]) & np.isfinite(values[name])
    errors = {
        name: audit.stats(np.abs(v[keep] - reference[keep]))
        for name, v in values.items()
    }
    return dict(possible=len(i), paired=int(keep.sum()), absolute_deg=errors)


def direction(travel, gps, chains, initial, meters):
    """Direction errors only where the initial attitude still fixes the local axes."""
    end = np.searchsorted(travel, travel + meters)
    i = np.flatnonzero(end < len(gps))
    i = i[np.logical_and.reduce([v.segments[end[i]] == 0 for v in chains.values()])]
    truth = gps[end[i], :2] - gps[i, :2]
    good = np.linalg.norm(truth, axis=1) >= 0.5
    values = {}
    for name, v in chains.items():
        d = (v.xyz[end[i]] - v.xyz[i]) @ initial.T
        good &= np.linalg.norm(d[:, :2], axis=1) >= 0.5
        values[name] = d[:, :2]
    h = truth[good]
    errors = {}
    for name, v in values.items():
        vec = v[good]
        det = vec[:, 1] * h[:, 0] - vec[:, 0] * h[:, 1]
        dot = np.einsum("ij,ij->i", vec, h)
        errors[name] = audit.stats(abs(np.rad2deg(np.arctan2(det, dot))))
    return dict(prefix_windows=len(i), paired=int(good.sum()), absolute_deg=errors)


def assess(root, folder, number):
    rows, inputs, initial, gps = measure.aligned(root, folder, number)
    chains = {k: measure.Chain.from_rows(x) for k, x in rows.items()}
    travel = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(gps, axis=0), axis=1))]
    return dict(
        inputs=inputs,
        prefix=launch(travel, gps, chains, initial),
        bend={str(m): bends(travel, gps, chains, m) for m in (5, 10, 25)},
        bearing={
            str(m): direction(travel, gps, chains, initial, m) for m in (5, 10, 25)
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--numbers", nargs="+", type=int, choices=record.ALL, default=record.ALL
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = {str(n): assess(a.root, a.observations, n) for n in a.numbers}
    blob = canonical(
        dict(format="stereo-trails-direction-1", exploratory=True, results=data)
    )
    print(record.write(a.out, blob, a.verify))


if __name__ == "__main__":
    main()
