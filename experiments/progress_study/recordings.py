"""Build observations and labels separately from verified fixed-goal drives."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import io
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from corridor_study import models, panel, score, choice
from . import flights, evidence
from .evidence import TICKS, TIMES, Inputs, observe

PARTS = ("fit", "tune", "calibration")


@dataclass(frozen=True)
class Tape:
    inputs: Inputs
    labels: dict
    identity: str

    @property
    def quiet(self):
        return self.labels["good"]

    @property
    def missed(self):
        return self.labels["miss"]

    @property
    def active(self):
        # Restrict evaluation after the fact only. In particular a censored
        # contact or hold time is never a feature or training input.
        limit = self.labels["end_ms"][:, None]
        return TIMES[None, :] < limit


def check_label(stat):
    outcome = stat["original"]
    contact = stat["impact"]["first_ms"]
    hold = stat["first_hold"]
    active = not stat["declined"]
    good = stat["no_contact_success"]
    late = outcome["end_m"] > 0.25
    miss = active and contact is None and hold is None and late
    e = 8200 if hold is None else hold * 20
    return dict(
        active=active,
        good=good,
        miss=miss,
        end_ms=min(e, contact) if contact is not None else e,
        first_ms=-1 if contact is None else contact,
        declined=stat["declined"],
        end_m=outcome["end_m"],
    )


def samples(spec, row, arrays):
    c = flights.course(spec["seed"], spec["part"], row["index"])
    if row["reference"] != asdict(c.route) or set(row["arms"]) != set(spec["arms"]):
        raise ValueError("progress pairing")
    setting = choice.Settings(**spec["settings"])
    records = []
    for j, k in enumerate(spec["arms"]):
        r = row["arms"][k]
        raw = {name: v[j] for name, v in arrays.items()}
        score.recompute(r, raw, c.route, setting)
        m = raw["poses"][TICKS] + c.poses
        x = observe(m[None], raw["intended"][None], raw["commands"][None])
        records.append(
            dict(
                index=row["index"],
                arm=k,
                part=spec["part"],
                **check_label(r["summary"]),
                **{k: v[0] for k, v in vars(x).items()},
            )
        )
    return records


def all_fixed(root, part):
    spec, entries, key = panel.inventory(root, part)
    if (
        spec["seed"] != panel.SEED
        or spec["groups"] != panel.SIZES[part]
        or spec["arms"] != list(models.ARMS)
    ):
        raise ValueError("original development panel")

    def each():
        for block in entries:
            raw = panel.load(root / part, block)
            for i, r in enumerate(block["rows"]):
                yield r, {k: v[i] for k, v in raw.items()}

    return spec, each(), key


def all_new(root, part):
    source = flights.source(root, part)
    if (
        source.recipe["seed"] != flights.SEED
        or source.recipe["groups"] != flights.SIZES[part]
    ):
        raise ValueError("unexpected qualification inputs")
    return source.recipe, source.read(), source.inventory()[1]


def unique(rows):
    """Within each course, count identical observation histories just once."""
    seen = set()
    for r in rows:
        signature = (r["index"], *(r[k].tobytes() for k in Inputs.__annotations__))
        if signature not in seen:
            yield r
            seen.add(signature)


def partition(i):
    return "fit" if i < 160 else ("tune" if i < 192 else "calibration")


def store(out, rows, sources, models, name, verify):
    if not rows:
        raise ValueError("no tracking records")
    raw = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    buf = io.BytesIO()
    np.savez_compressed(buf, **raw)
    blob = buf.getvalue()
    meta = canonical(
        dict(
            format="progress-tape-1",
            scope="synthetic",
            sources=sources,
            models=models,
            name=name,
            n=len(rows),
            sha256=digest(blob),
            extractor=digest(Path(__file__).read_bytes()),
            evidence=digest(Path(evidence.__file__).read_bytes()),
        )
    )
    for path, value in [(out / (name + ".npz"), blob), (out / (name + ".json"), meta)]:
        if verify:
            if path.read_bytes() != value:
                raise ValueError("changed progress observations " + name)
        else:
            seal(path, value)
    return digest(meta)


def build(root, out, *, evaluation=False, verify=False, progress=None):
    sources = {}
    identity = None
    groups = {}
    source = all_new if evaluation else all_fixed
    for part in flights.SIZES if evaluation else panel.SIZES:
        spec, stream, key = source(root, part)
        if identity is None:
            identity = spec["models"]
        if identity != spec["models"]:
            raise ValueError("changed fitted predictors")
        sources[part] = key
        for row, arrays in stream:
            values = samples(spec, row, arrays)
            name = part if evaluation else partition(row["index"])
            groups.setdefault(name, []).extend(values)
        if progress:
            progress(part)
    result = {}
    for k, rows in groups.items():
        if not evaluation:
            rows = [r for r in unique(rows) if r["active"]]
        result[k] = store(out, rows, sources, identity, k, verify)
    return result


def read(root, name):
    if name not in (*PARTS, *flights.SIZES):
        raise ValueError("progress partition")
    blob = (root / (name + ".npz")).read_bytes()
    meta = (root / (name + ".json")).read_bytes()
    d = parse(meta)
    if (
        canonical(d) != meta
        or d["name"] != name
        or d["format"] != "progress-tape-1"
        or d["scope"] != "synthetic"
        or d["sha256"] != digest(blob)
        or d["evidence"] != digest(Path(evidence.__file__).read_bytes())
        or d["extractor"] != digest(Path(__file__).read_bytes())
    ):
        raise ValueError("progress tape identity")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        info = dict(z)
    if any(len(x) != d["n"] for x in info.values()):
        raise ValueError("progress row count")
    x = Inputs(**{k: info.pop(k) for k in Inputs.__annotations__})
    x.check()
    if name in PARTS and any(partition(i) != name for i in info["index"]):
        raise ValueError("overlapping split")
    if name in flights.SIZES and not (
        np.array_equal(
            info["index"], np.repeat(np.arange(flights.SIZES[name]), len(flights.ARMS))
        )
        and np.array_equal(info["arm"], np.tile(flights.ARMS, flights.SIZES[name]))
        and (info["part"] == name).all()
    ):
        raise ValueError("unexpected arm or course order")
    return Tape(x, info, digest(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--evaluation", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(build(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))
