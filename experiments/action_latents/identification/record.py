"""Create matched calibration histories without opening the drive outcome fields."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import natural, canonical, digest, parse
from . import pad, design
from .. import corpus


def source_files():
    p = Path(__file__).parent
    return {
        name: digest((p / name).read_bytes())
        for name in (
            "record.py",
            "pad.py",
            "design.py",
            "sampler.cpp",
            "CMakeLists.txt",
            "../../contact_study/replay.py",
            "../../../tools/contact_sampling/sampling.hpp",
        )
    }


def make(part, source, count, items, commands, workers):
    def one(e):
        start = e["first"]
        bound = corpus.read(source, part, e, keys=("past", "plans"))
        rows = []
        for i in range(min(e["count"], count - start)):
            record = pad.generate(part, start + i, commands)
            for field in ("past", "plans"):
                if not np.array_equal(record[field], bound[field][i]):
                    raise ValueError("unmatched calibration vehicle")
            rows.append(record)
        return {
            k: np.stack([r[k] for r in rows]) for k in ("gyro", "actual", "metrics")
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = []
        for j, group in enumerate(
            pool.map(one, (e for e in items if e["first"] < count)), 1
        ):
            values.append(group)
            if j % 16 == 0:
                print(part, min(j * corpus.SHARD, count), flush=True)
    return {k: np.concatenate([r[k] for r in values]) for k in values[0]}


def create(root, part, dest, *, workers=1, limit=None, verify=False):
    natural(workers, 1, 12)
    source = root / "source"
    if part not in pad.PARTS or limit is not None and part not in ("fit", "dev"):
        raise ValueError("unknown part or pilot")
    cfg, items, key = corpus.catalog(source, part)
    count = cfg["groups"] if limit is None else natural(limit, 1, cfg["groups"])
    if limit is None and cfg != corpus.recipe(part, corpus.COUNTS[part]):
        raise ValueError("wrong drive population")
    start = perf_counter()
    controls = pad.configuration()
    arrays = make(part, source, count, items, controls, workers)
    raw = corpus.encode({"gyro": arrays.pop("gyro")})
    physical = corpus.encode(arrays)
    cfg = dict(
        version="pad-1",
        part=part,
        groups=count,
        source=key,
        files=source_files(),
        names=list(design.NAMES),
        profiles=pad.SIGNATURE,
        columns=list(pad.COLUMNS),
        pilot=limit is not None,
        observation=digest(raw),
        audit=digest(physical),
    )
    blob = canonical(cfg)
    for name, content in (
        ("gyro.npz", raw),
        ("physical.npz", physical),
        ("index.json", blob),
    ):
        corpus.write_once(dest / part / name, content, verify)
    checked = load(dest, part, key, digest(blob), pilot=limit is not None)
    checked.audit()
    return digest(blob), perf_counter() - start


def read(path, expected, shapes):
    blob = path.read_bytes()
    if digest(blob) != expected or len(blob) > 12_000_000:
        raise ValueError("pad data changed")
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        if sorted(z.files) != sorted(shapes):
            raise ValueError("wrong pad fields")
        values = {}
        for name, (shape, dtype) in shapes.items():
            x = z[name]
            if (
                x.shape != shape
                or x.dtype != np.dtype(dtype)
                or not np.isfinite(x).all()
            ):
                raise ValueError("invalid pad column")
            x.flags.writeable = False
            values[name] = x
    return values


@dataclass(frozen=True)
class Recording:
    directory: Path
    observation: np.ndarray
    config: dict
    identity: str

    def audit(self):
        n = len(self.observation)
        return read(
            self.directory / "physical.npz",
            self.config["audit"],
            dict(actual=((n, 4, 20), "<f4"), metrics=((n, 4, len(pad.COLUMNS)), "<f8")),
        )


def load(root, part, source, signature, *, pilot=False):
    if part not in pad.PARTS or pilot and part not in ("fit", "dev"):
        raise ValueError("unknown recording")
    directory = root / part
    raw = (directory / "index.json").read_bytes()
    cfg = parse(raw)
    n = natural(cfg["groups"], 1, corpus.COUNTS[part])
    if (
        digest(raw) != signature
        or canonical(cfg) != raw
        or cfg["source"] != source
        or cfg["profiles"] != pad.SIGNATURE
        or cfg["part"] != part
        or cfg["version"] != "pad-1"
        or cfg["files"] != source_files()
        or cfg["names"] != list(design.NAMES)
        or cfg["columns"] != list(pad.COLUMNS)
        or cfg["pilot"] is not pilot
        or not pilot
        and n != corpus.COUNTS[part]
    ):
        raise ValueError("unexpected pad identity")
    values = read(
        directory / "gyro.npz", cfg["observation"], {"gyro": ((n, 4, 20), "<f4")}
    )["gyro"]
    if np.max(abs(values)) > 8:
        raise ValueError("invalid calibration gyro")
    return Recording(directory, values, cfg, signature)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", choices=pad.PARTS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    timing = {}
    for part in args.parts:
        signature, timing[part] = create(
            args.root,
            part,
            args.out,
            workers=args.workers,
            limit=args.limit,
            verify=args.verify,
        )
        print(part, signature, timing[part], flush=True)
    if args.timing:
        corpus.write_once(args.timing, canonical(timing), False)


if __name__ == "__main__":
    main()
