"""Write-once shards shared by stationary stereo data and observation caches."""

from __future__ import annotations

import io
from pathlib import Path
from time import perf_counter

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from terrain_forecast.corpus import chunks


def encode(arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def load(path, entry, validate):
    blob = path.read_bytes()
    if digest(blob) != entry["sha256"]:
        raise ValueError("stereo archive digest")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        samples = dict(z)
    validate(samples, entry["count"])
    return samples


def metadata(spec, first, count, name, identity):
    return dict(
        recipe=digest(canonical(spec)),
        first=first,
        count=count,
        name=name,
        sha256=identity,
    )


def inventory(folder, spec):
    raw = (folder / "manifest.json").read_bytes()
    doc = parse(raw)
    if (
        canonical(doc) != raw
        or canonical(doc["recipe"]) != canonical(spec)
        or (folder / "recipe.json").read_bytes() != canonical(spec)
    ):
        raise ValueError("stationary stereo recipe")
    for (start, n, name), entry in zip(chunks(spec), doc["parts"], strict=True):
        expected = metadata(spec, start, n, name, entry["sha256"])
        if entry != expected or (
            folder / Path(name).with_suffix(".json")
        ).read_bytes() != canonical(entry):
            raise ValueError("stereo archive order")
    return doc["parts"], digest(raw)


def build(folder, spec, generate, validate, *, verify=False, progress=None):
    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("different stereo capture " + path.name)
        else:
            seal(path, value)

    start = perf_counter()
    publish(folder / "recipe.json", canonical(spec))
    parts = []
    for first, n, name in chunks(spec):
        path = folder / name
        desc = path.with_suffix(".json")
        if verify or not desc.exists():
            d = generate(first, n, name)
            validate(d, n)
            raw = encode(d)
            publish(path, raw)
            entry = metadata(spec, first, n, name, digest(raw))
            publish(desc, canonical(entry))
        else:
            row = parse(desc.read_bytes())
            entry = metadata(spec, first, n, name, row["sha256"])
            if desc.read_bytes() != canonical(entry):
                raise ValueError("stereo cache conflict")
            load(path, entry, validate)
        parts.append(entry)
        if progress and (len(parts) % 4 == 0 or first + n == spec["groups"]):
            progress(
                f"{spec['part']} {first + n}/{spec['groups']} in {perf_counter() - start:.1f}s"
            )
    publish(folder / "manifest.json", canonical(dict(recipe=spec, parts=parts)))
    return inventory(folder, spec)[1]
