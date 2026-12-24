"""Freeze causal response inputs, paired observations and independent path targets."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse
import io
from time import perf_counter

import numpy as np
from rover_replay.records import digest, canonical, parse, seal
from rover_dynamics.observations import relative
from ground_motion import corpus as C, generate as G, inputs as I
from slip_recovery import dataset as D, render as R
from visual_response import profile as P, window
from . import features as F

ORIGINS = tuple(range(20, 31))
N = len(ORIGINS)
MIXED = (*G.TRAIN, "dev")
PARTS = (*MIXED, *R.PARTS)
FIT = (*G.TRAIN, *(k for k in R.PARTS if k.startswith("train")))
DEV = ("dev", *("dev-" + k for k in R.VIEWS))
CAL = tuple("cal-" + k for k in R.VIEWS)
SCHEMA = dict(
    evidence=(50, F.WIDTH),
    requests=(50, 2),
    recurrent=(N, 20, 3),
    identified=(N, 20, 3),
    target=(N, 20, 3),
)


def code():
    return {
        **D.fingerprint(),
        "prior": P.PROFILE,
        "reader": digest(Path(P.__file__).read_bytes()),
        "features": digest(Path(F.__file__).read_bytes()),
        "archive": digest(Path(__file__).read_bytes()),
    }


def path_windows(poses):
    return np.stack(
        [
            relative(poses[:, i : i + 20].astype(float), poses[:, i - 1].astype(float))
            for i in ORIGINS
        ],
        axis=1,
    ).astype("f4")


def windows(a, *, future=False):
    return np.stack(
        [a[:, i : i + 20] if future else a[:, i - 20 : i] for i in ORIGINS], axis=1
    ).reshape(-1, 20, a.shape[-1])


def freeze(raw, net):
    if set(raw) != {"images", "quality", "raw", "ground"}:
        raise ValueError("unexpected input to progress estimator")
    inputs = I.prepare(raw, "dual")
    u = raw["raw"][..., :2]
    n = len(u)
    motion = np.concatenate(
        (inputs.choices[..., 2, :], inputs.omega[..., None]), -1
    ).astype("f4")
    features = F.channels(
        u, motion, inputs.choices[..., 0, :], inputs.mask[..., 2], raw["ground"]
    )
    past = window.History(windows(u), windows(motion))
    future = windows(u, future=True)
    proposal = net.condition(past)
    learned = proposal.predict(future)
    analytic = proposal.conditions.state.predict(future)
    return dict(
        evidence=features,
        requests=u,
        recurrent=learned.twist.reshape(n, N, 20, 3).astype("f4"),
        identified=analytic.twist.reshape(n, N, 20, 3).astype("f4"),
    )


def check(a, n):
    if not n or set(a) != set(SCHEMA):
        raise ValueError("missing frozen signals")
    for k, shape in SCHEMA.items():
        F.finite(
            a[k],
            (n, *shape),
            1.20001 if k == "requests" else 6.00001 if k == "evidence" else 20.0,
        )
        if a[k].dtype != np.float32:
            raise ValueError("numeric format")
    e = a["evidence"]
    if not np.isin(e[..., [14, 17]], (0.0, 1.0)).all() or np.any(
        e[..., 17:][e[..., 17] == 0]
    ):
        raise ValueError("measured evidence flags")
    if not np.allclose(e[..., 0], a["requests"].mean(-1), atol=1e-6, rtol=0):
        raise ValueError("unmatched request and sensor data")


@dataclass(frozen=True)
class Panel:
    arrays: dict
    drives: tuple
    photos: tuple
    inputs: dict
    keys: dict

    def __len__(self):
        return len(self.drives)

    def take(self, use):
        return Panel(
            {k: v[use] for k, v in self.arrays.items()},
            self.drives[use],
            self.photos[use],
            self.inputs,
            self.keys,
        )


def match(views):
    if not views:
        raise ValueError("empty panel")
    a = views[0]
    for b in views[1:]:
        if (
            a.drives != b.drives
            or a.photos == b.photos
            or not np.array_equal(a.arrays["target"], b.arrays["target"])
            or not np.array_equal(a.arrays["requests"], b.arrays["requests"])
        ):
            raise ValueError("inconsistent paired drives")


def separate(*panels):
    ids = [k for p in panels for k in p.drives]
    if len(ids) != len(set(ids)):
        raise ValueError("repeated physical drive")


def read(folder, part, *, pilot=False):
    if part not in PARTS:
        raise ValueError("unknown forecast split")
    raw = (folder / (part + ".json")).read_bytes()
    d = parse(raw)
    blob = (folder / (part + ".npz")).read_bytes()
    if (
        canonical(d) + b"\n" != raw
        or d["format"] != "progress-forecast-1"
        or d["scope"] != "synthetic"
        or d["pilot"] is not pilot
        or d["part"] != part
        or d["payload"] != digest(blob)
        or d["code"] != code()
        or len(d["photos"]) != len(d["drives"])
    ):
        raise ValueError("different drive archive")
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        if len(set(f.files)) != len(f.files):
            raise ValueError("duplicate sensor input")
        data = dict(f)
    check(data, len(d["drives"]))
    panel = Panel(
        data, tuple(d["drives"]), tuple(d["photos"]), d["inputs"], {part: digest(raw)}
    )
    separate(panel)
    return panel


def capture(source, folder, part, *, verify=False):
    d = (
        C.load(source.earlier, (part,), pilot=source.pilot)
        if part in MIXED
        else source.load(part)
    )
    C.separate(d)
    net = P.load()
    runs = []
    for j in range(0, len(d.truth), 16):
        runs.append(freeze({k: v[j : j + 16] for k, v in d.raw.items()}, net))
    signals = {k: np.concatenate([v[k] for v in runs], 0) for k in runs[0]}
    # Only now expose any positions.
    signals["target"] = path_windows(d.truth)
    check(signals, len(d.truth))
    buf = io.BytesIO()
    np.savez_compressed(buf, **signals)
    blob = buf.getvalue()
    doc = dict(
        format="progress-forecast-1",
        scope="synthetic",
        pilot=source.pilot,
        part=part,
        code=code(),
        inputs=d.keys,
        drives=list(d.identities),
        photos=list(d.photos),
        payload=digest(blob),
        numpy=np.__version__,
    )
    for suffix, raw in ((".npz", blob), (".json", canonical(doc) + b"\n")):
        path = folder / (part + suffix)
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("changed forecast evidence")
        else:
            seal(path, raw)
    return read(folder, part, pilot=source.pilot).keys[part]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("search", "rendered", "ground", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("parts", nargs="+", choices=PARTS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    source = D.Inputs(a.search, a.rendered, a.ground, a.pilot)
    for part in a.parts:
        t = perf_counter()
        key = capture(source, a.output, part, verify=a.verify)
        print(part, key, round(perf_counter() - t, 2), flush=True)


if __name__ == "__main__":
    main()
