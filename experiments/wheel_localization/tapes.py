"""Materialize noisy rate summaries separately from reference positions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np
from rover_dynamics.episodes import inventory, load_chunk, MATCHED, SPLITS
from rover_dynamics.observations import relative
from rover_replay.records import digest, parse, canonical, seal
from . import signals as S

EXTRA = 563883
ORIGINAL = 83771
FRESH = 831557
FAULTS = ("clean", "skip_zero", "radius", "gyro_delay", "yaw_drift", "flipped")
ROOT = Path(__file__).parent


@dataclass(frozen=True)
class Tape:
    raw: np.ndarray
    truth: np.ndarray
    key: str = ""

    def __post_init__(self):
        n, t, _ = self.raw.shape
        S.finite(self.raw, (n, t, S.COLUMNS), 100)
        S.finite(self.truth, (n, t, 3), 100)
        if not n or not t:
            raise ValueError("empty tape")

    def __len__(self):
        return len(self.raw)

    def take(self, index):
        return Tape(self.raw[index], self.truth[index], self.key)

    @classmethod
    def join(cls, parts):
        return cls(
            np.concatenate([p.raw for p in parts]),
            np.concatenate([p.truth for p in parts]),
            digest(canonical([p.key for p in parts])),
        )


def observations(raw, seed, split, index, fault):
    domain = SPLITS["reference" if split in MATCHED else split]
    rng = np.random.default_rng([seed, domain, index, 360341])
    channels = S.measured(raw["rates"], raw["twist"][:, :, 2], rng, fault=fault)
    inputs = S.reduce(raw["commands"], channels)
    pose = raw["pose"].astype(float)
    path = relative(pose[:, S.BLOCK :: S.BLOCK], pose[:, 0])
    return Tape(inputs, path.astype(np.float32))


def pack(source, out, part, fault, verify):
    directory = source / part
    recipe, files, key = inventory(directory, part)
    if recipe["chunk"] != 64 or recipe["simulator"] != "3.3.7":
        raise ValueError("unexpected simulation recipe")
    output = out / (part + "-" + fault)
    parts = []
    for f in files:
        raw = load_chunk(directory, f)
        parts.append(observations(raw, recipe["seed"], part, f["offset"], fault))
    s = Tape.join(parts)
    buf = io.BytesIO()
    np.savez(buf, raw=s.raw, truth=s.truth)
    data = buf.getvalue()
    meta = (
        canonical(
            dict(
                format="wheel-traces-1",
                kind=part,
                fault=fault,
                sha=digest(data),
                seed=recipe["seed"],
                count=len(s),
                source=key,
                code=code(),
            )
        )
        + b"\n"
    )
    for path, blob in (
        (output.with_suffix(".npz"), data),
        (output.with_suffix(".json"), meta),
    ):
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("different sensor archive")
        else:
            seal(path, blob)
    return digest(meta)


def code():
    return {p: digest((ROOT / p).read_bytes()) for p in ("signals.py", "tapes.py")}


def read(root, part, seed, n, fault="clean"):
    base = Path(root) / (part + "-" + fault)
    contents = base.with_suffix(".json").read_bytes()
    info = parse(contents)
    payload = base.with_suffix(".npz").read_bytes()
    expected = dict(
        format="wheel-traces-1",
        kind=part,
        fault=fault,
        seed=seed,
        count=n,
        sha=digest(payload),
        source=info["source"],
        code=code(),
    )
    if canonical(expected) + b"\n" != contents:
        raise ValueError("unmatched sensor archive")
    with np.load(io.BytesIO(payload), allow_pickle=False) as x:
        if set(x.files) != {"raw", "truth"} or x["raw"].shape != (n, 50, S.COLUMNS):
            raise ValueError("unmatched tape fields")
        return Tape(x["raw"], x["truth"], digest(contents))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", choices=SPLITS)
    p.add_argument("--fault", choices=FAULTS, default="clean")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for part in args.parts:
        print(
            part,
            args.fault,
            pack(args.source, args.out, part, args.fault, args.verify),
            flush=True,
        )


if __name__ == "__main__":
    main()
