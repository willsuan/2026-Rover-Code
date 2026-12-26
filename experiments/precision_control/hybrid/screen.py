"""Screen brief-loss forecasts on the same recorded prefix and future requests."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_dynamics.scores import wrapped
from rover_replay.records import canonical, digest, parse, seal
from trajectory_study import route

from .. import ledger as first
from . import predict as P

CSV = "screen.csv"
JSON = "screen.json"
OUT = Path(__file__).with_name("evidence")
KEYS = ("last_m", "path_m", "speed_mps", "receipt_m")
HEADER = (
    "index",
    "first_gap_ms",
    "declined",
    "supported",
    "active_slots",
    *(k + "_" + key for k in P.METHODS for key in KEYS),
)


def forecast(method, begin, requests, motion, available, active):
    """Only requests, measured velocities, support and the independent inhibition flag."""
    anchor = begin - 1
    section = slice(max(0, anchor - P.PAST), anchor)
    method_ok = P.available(available[section])
    model = (
        P.Forecast(method, requests[section], motion[section]) if method_ok else None
    )
    series = []
    for age in range(1, P.MAXIMUM + 1):
        t = anchor + age - 1
        z = motion[t].copy()
        if model is not None and active[t]:
            z[0] = model.advance(age, requests[t], z)
        series.append(z)
    return np.stack(series), bool(method_ok)


def displacement(velocity):
    z = velocity.astype(float)
    turn = 0.1 * z[:, 2]
    yaw = np.cumsum(turn) - 0.5 * turn
    c, s = np.cos(yaw), np.sin(yaw)
    return 0.1 * np.cumsum(
        np.column_stack((c * z[:, 0] - s * z[:, 1], s * z[:, 0] + c * z[:, 1])), axis=0
    )


def errors(velocity, truth):
    step = np.diff(truth[:, :2], axis=0)
    yaw = truth[:-1, 2] + 0.5 * wrapped(np.diff(truth[:, 2]))
    actual = (np.cos(yaw) * step[:, 0] + np.sin(yaw) * step[:, 1]) / 0.1
    speed = np.mean(abs(actual[:-1] - velocity[:-1, 0]))
    true_move = route.local(truth, truth[0])[1:, :2]
    delta = np.linalg.norm(displacement(velocity) - true_move, axis=1)
    return tuple(map(float, (delta[-2], delta[:-1].mean(), speed, delta[-1])))


def measure(index, lost, hold, x):
    begin = lost[0]
    end = begin + 8
    anchor = begin - 1
    if lost != list(range(begin, end)) or begin % 2 or not 12 <= begin <= 54:
        raise ValueError("changed outage")
    if hold == 0:
        return [index, 100 * begin, 1, 0, 0, *([None] * (len(HEADER) - 5))]
    active = np.arange(1, 83) * 5 < (hold if hold is not None else 411)
    n = int(active[anchor:end].sum())
    if (
        x["received"][begin:end].any()
        or x["supported"][anchor:end].any()
        or not x["received"][anchor]
        or not x["received"][end]
    ):
        raise ValueError("not an eight-slot adjacent-image outage")
    requests = x["commands"].reshape(82, 5, 2).mean(1).astype("f4")
    raw = x["motion"]
    onset = x["estimate"][anchor : end + 1]
    if not np.allclose(
        route.local(onset, onset[0])[1:, :2],
        displacement(raw[anchor:end]),
        atol=1e-10,
        rtol=0,
    ):
        raise ValueError("native motion differs from integrated pose")
    result = []
    for method in P.METHODS:
        predicted, supported = forecast(
            method, begin, requests, raw, x["supported"], active
        )
        result.extend(errors(predicted, x["poses"][5 * anchor : 5 * end + 1 : 5]))
    return [index, 100 * begin, 0, int(supported), n, *result]


def capture(root):
    from study_io import opencv
    import cv2
    from .. import archive, reader

    opencv.serial()
    cv2.setRNGSeed(30)
    repo = archive.source(root, "combined", archive.S.setup(True))
    key = repo.inventory()[1]
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEADER)
    j = reader.ARMS.index("incumbent")
    for row, raw in repo.read():
        law = row["arms"]["incumbent"]["summary"]
        x = {k: v[j] for k, v in raw.items()}
        writer.writerow(measure(row["index"], row["lost"], law["first_hold"], x))
    return text.getvalue().encode("ascii"), key


def read(data):
    items = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(items, ())) != HEADER:
        raise ValueError("different development fields")
    records = []
    for i in range(256):
        row = next(items, [])
        if len(row) != len(HEADER) or row[0] != str(i):
            raise ValueError("missing development request")
        begin, refused, supported, active = map(int, row[1:5])
        if (
            begin % 200
            or not 1200 <= begin <= 5400
            or refused not in (0, 1)
            or supported not in (0, 1)
            or not 0 <= active <= 9
            or (refused and (supported or active or any(row[5:])))
        ):
            raise ValueError("invalid development request")
        methods = {}
        if not refused:
            x = np.asarray(row[5:], float).reshape(len(P.METHODS), len(KEYS))
            if (
                not np.isfinite(x).all()
                or (x < 0).any()
                or ((not supported or not active) and not (x == x[0]).all())
            ):
                raise ValueError("invalid forecast errors")
            for method, values in zip(P.METHODS, x.tolist(), strict=True):
                methods[method] = dict(zip(KEYS, values, strict=True))
        records.append(
            dict(
                methods,
                late=begin + 800 > 5200,
                declined=refused,
                supported=supported,
                active=active,
            )
        )
    if next(items, None) is not None:
        raise ValueError("extra development request")
    return records


def describe(rows):
    drives = [z for z in rows if not z["declined"]]
    outcomes = {}
    for method in P.METHODS:
        delta = np.array([z[method]["last_m"] - z["native"]["last_m"] for z in drives])
        outcomes[method] = dict(
            helped=int((delta < 0).sum()),
            hurt=int((delta > 0).sum()),
            **{
                key: first.describe(np.array([z[method][key] for z in drives]))
                for key in KEYS
            },
        )
    return dict(
        n=len(rows),
        departures=len(drives),
        supported=sum(z["supported"] for z in drives),
        held_by_receipt=sum(z["active"] < P.MAXIMUM for z in drives),
        forecast_slots=sum(z["active"] * z["supported"] for z in drives),
        methods=outcomes,
    )


def choose(groups):
    def passed(method):
        result = groups["all"]["methods"]
        a, b = result[method], result["native"]
        if not (
            all(a[k]["mean"] < b[k]["mean"] for k in KEYS[:3])
            and a["last_m"]["p95"] < b["last_m"]["p95"]
        ):
            return False
        return all(
            group["methods"][method]["last_m"]["mean"]
            <= group["methods"]["native"]["last_m"]["mean"]
            for group in (groups["earlier"], groups["overlap"])
        )

    names = [k for k in P.METHODS[1:] if passed(k)]
    return names, min(
        names,
        key=lambda k: groups["all"]["methods"][k]["last_m"]["mean"],
        default="native",
    )


def release(out, *, archive=None, verify=False, primary=None):
    if archive is None:
        data = (out / CSV).read_bytes()
        manifest = parse((out / JSON).read_bytes())["manifest"]
    else:
        data, manifest = capture(archive)
    if primary is not None:
        first.verify(primary)
        origin = parse((primary / first.JSON).read_bytes())["origin"]
        if origin["manifests"]["combined"] != manifest:
            raise ValueError("different combined archive")
        controls = first.read((primary / first.CSV).read_bytes())["combined"]
    rows = read(data)
    if primary is not None:
        stamped = list(csv.DictReader(StringIO(data.decode("ascii"))))
        for event, row, trial in zip(stamped, rows, controls, strict=True):
            record = trial["incumbent"]
            hold = record["hold_ms"]
            clock = int(event["first_gap_ms"]) + 100 * np.arange(9)
            active = int((clock < (hold if hold is not None else 8220)).sum())
            if row["active"] != active or record["declined"] != row["declined"]:
                raise ValueError("different inhibition history")
    groups = dict(
        all=describe(rows),
        earlier=describe([r for r in rows if not r["late"]]),
        overlap=describe([r for r in rows if r["late"]]),
    )
    names, winner = choose(groups)
    raw = (
        canonical(
            first.rounded(
                dict(
                    format="gap-development-1",
                    scope="synthetic",
                    development=True,
                    manifest=manifest,
                    csv=digest(data),
                    selected=winner,
                    qualifying=names,
                    groups=groups,
                    design=digest(Path(__file__).with_name("SCREEN.md").read_bytes()),
                )
            )
        )
        + b"\n"
    )
    for name, expected in ((CSV, data), (JSON, raw)):
        if verify or archive is None:
            if (out / name).read_bytes() != expected:
                raise ValueError("changed development screen")
        else:
            seal(out / name, expected)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--primary", type=Path)
    p.add_argument("--verify", action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
