"""Record, resume and verify matched simulation cases for contact screening."""

from __future__ import annotations
import argparse
import io
from pathlib import Path
import time
import numpy as np

from rover_replay import drive
from rover_replay.records import canonical, digest, natural, parse, seal
from terrain_forecast.corpus import specification, chunks
from terrain_forecast.sensor import SHAPE
from . import replay, scenarios
from .scenarios import BASE_SEED, PARTITIONS, ALTERNATE

SIZES = {
    "past": (20, 2),
    "encoder": (20, 6),
    "gyro": (20,),
    "plans": (7, 20, 2),
    "disparity": SHAPE,
    "path": (7, 20, 3),
    "tilt": (7, 20),
    "touch": (7, 20),
    "sampled": (7, 20),
    "peak": (7,),
    "first_ms": (7,),
}
DTYPES = {
    "disparity": "<u2",
    "substitute": "<u2",
    "first_ms": "<u2",
    "touch": "?",
    "sampled": "?",
}


def recipe(seed, split, count, block):
    if split not in PARTITIONS:
        raise ValueError("contact split")
    parent = specification(seed, "ranking", count, block)
    src = Path(__file__).resolve()
    core = src.parents[2] / "tools" / "contact_sampling"
    code = (
        src,
        Path(drive.__file__),
        Path(replay.__file__),
        Path(scenarios.__file__),
        core / "sampling.hpp",
        core / "binding.cpp",
    )
    return dict(
        version="contact-fixture-1",
        simulator=parent["simulator"],
        numpy=parent["numpy"],
        seed=natural(seed, 0, 2**32 - 1),
        split=split,
        groups=natural(count, 1, PARTITIONS[split][0]),
        chunk=natural(block, 1, 128),
        plans=7,
        source=parent["source"],
        revision=parent["revision"],
        contact_code={p.name: digest(p.read_bytes()) for p in code},
    )


def check(arrays, split, n):
    dimensions = dict(SIZES)
    if split in ALTERNATE:
        dimensions["substitute"] = SHAPE
    if set(arrays) != set(dimensions):
        raise ValueError("contact fields")
    for k, shape in dimensions.items():
        a = arrays[k]
        if (
            a.shape != (n, *shape)
            or a.dtype != np.dtype(DTYPES.get(k, "<f4"))
            or not np.isfinite(a).all()
        ):
            raise ValueError("contact dimensions or type: " + k)
    hit = arrays["touch"]
    first = arrays["first_ms"]
    peak = arrays["peak"]
    # A hit at a command boundary may belong to either adjoining interval.
    earliest = np.argmax(hit, axis=-1) * 100
    if (
        np.any(arrays["sampled"] & ~hit)
        or np.any((first != 65535) != hit.any(-1))
        or np.any(
            (first != 65535)
            & ((first % 2 != 0) | (first < earliest) | (first > earliest + 100))
        )
        or np.any((peak > 1.000001) & ~hit.any(-1))
        or np.any((peak < 0.999999) & hit.any(-1))
        or np.any(peak < 0)
        or np.any(arrays["tilt"] < 0)
        or np.max(abs(arrays["plans"])) > 0.951
        or np.max(abs(arrays["past"])) > 1.2
    ):
        raise ValueError("inconsistent contact label or control")


def build_chunk(info, offset, count, *, native=True, workers=1):
    items = []
    for j in range(offset, offset + count):
        try:
            items.append(
                scenarios.simulate(
                    info["seed"], info["split"], j, native=native, workers=workers
                )
            )
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"contact case {info['split']}/{j}") from exc
    arrays = {k: np.stack([a[k] for a in items]) for k in items[0]}
    check(arrays, info["split"], count)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def metadata(info, start, count, name, raw):
    return dict(
        first=start,
        count=count,
        name=name,
        sha256=digest(raw),
        recipe=digest(canonical(info)),
    )


def load(folder, entry, split):
    raw = (folder / entry["name"]).read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError("contact checksum")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arrays = dict(z)
    check(arrays, split, entry["count"])
    return arrays


def catalog(root, split):
    folder = root / split
    raw = (folder / "manifest.json").read_bytes()
    doc = parse(raw)
    info = doc["recipe"]
    expected = recipe(info["seed"], split, info["groups"], info["chunk"])
    if canonical(expected) != canonical(info) or (
        folder / "recipe.json"
    ).read_bytes() != canonical(info):
        raise ValueError("contact dataset recipe")
    for (j, n, name), part in zip(chunks(info), doc["parts"], strict=True):
        if (
            part["first"] != j
            or part["count"] != n
            or part["name"] != name
            or part["recipe"] != digest(canonical(info))
            or len(part["sha256"]) != 64
            or (folder / name).with_suffix(".json").read_bytes() != canonical(part)
        ):
            raise ValueError("contact inventory")
    return info, doc["parts"], digest(raw)


def build(root, info, *, native=True, workers=1, verify=False, progress=None):
    folder = root / info["split"]

    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("contact replay mismatch " + path.name)
        else:
            seal(path, value)

    publish(folder / "recipe.json", canonical(info))
    begin = time.perf_counter()
    entries = []
    for start, count, name in chunks(info):
        data = folder / name
        summary = data.with_suffix(".json")
        if verify or not summary.exists():
            raw = build_chunk(info, start, count, native=native, workers=workers)
            publish(data, raw)
            entry = metadata(info, start, count, name, raw)
            publish(summary, canonical(entry))
        else:
            raw = data.read_bytes()
            entry = metadata(info, start, count, name, raw)
            if summary.read_bytes() != canonical(entry):
                raise ValueError("contact resume conflict")
            load(folder, entry, info["split"])
        entries.append(entry)
        if progress:
            progress(
                f"{info['split']} {start + count}/{info['groups']} in {time.perf_counter() - begin:.2f}s"
            )
    publish(folder / "manifest.json", canonical(dict(recipe=info, parts=entries)))
    return catalog(root, info["split"])[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=PARTITIONS, nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=BASE_SEED)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--serial-reference", action="store_true")
    a = p.parse_args()
    for split in a.split:
        n = a.count if a.count is not None else PARTITIONS[split][0]
        info = recipe(a.seed, split, n, a.chunk)
        print(
            build(
                a.root,
                info,
                native=not a.serial_reference,
                workers=a.workers,
                verify=a.verify,
                progress=lambda s: print(s, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
