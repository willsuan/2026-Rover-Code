"""Seal indexed summaries and aligned numeric arrays in small blocks.

A canonical recipe includes all experiment settings and identities. Digest
checks detect changed bytes, while a full replay also recomputes the data.
All filenames are derived locally. Only consume trusted local run outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal


@dataclass(frozen=True)
class Block:
    folder: Path
    first: int
    count: int

    @property
    def index(self):
        return self.folder / f"group-{self.first:06d}.json"

    @property
    def payload(self):
        return self.index.with_suffix(".npz")

    def load(self, recipe_key, check, *, expected=None):
        raw = self.index.read_bytes()
        info = parse(raw)
        if expected is not None and digest(raw) != expected:
            raise ValueError("changed index digest")
        blob = self.payload.read_bytes()
        rows = info["rows"]
        validate_rows(self, rows)
        if raw != metadata(recipe_key, self, blob, rows):
            raise ValueError("changed measurement block")
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            if len(set(f.files)) != len(f.files):
                raise ValueError("duplicate array")
            arrays = dict(f)
        check(arrays, self.count)
        return rows, arrays, digest(raw)


def validate_rows(block, rows):
    if (
        not isinstance(rows, list)
        or len(rows) != block.count
        or any(
            type(row["index"]) is not int or row["index"] != block.first + j
            for j, row in enumerate(rows)
        )
    ):
        raise ValueError("invalid block order")


def metadata(recipe_key, block, blob, rows):
    return canonical(
        dict(
            first=block.first,
            count=block.count,
            recipe=recipe_key,
            sha256=digest(blob),
            rows=rows,
        )
    )


@dataclass(frozen=True)
class Archive:
    folder: Path
    recipe: dict
    check: Callable

    def __post_init__(self):
        natural(self.recipe["groups"], 1, 50000)
        natural(self.recipe["chunk"], 1, 128)

    @property
    def key(self):
        return digest(canonical(self.recipe))

    @property
    def recipe_file(self):
        return self.folder / "recipe.json"

    @property
    def manifest(self):
        return self.folder / "manifest.json"

    def blocks(self):
        n = self.recipe["groups"]
        step = self.recipe["chunk"]
        for first in range(0, n, step):
            yield Block(self.folder, first, min(step, n - first))

    def publish(self, produce, *, verify=False, progress=None):
        def save(path, raw):
            if verify:
                if path.read_bytes() != raw:
                    raise ValueError("replay mismatch " + str(path))
            else:
                seal(path, raw)

        save(self.recipe_file, canonical(self.recipe))
        keys = []
        start = perf_counter()
        signature = self.key
        for block in self.blocks():
            if verify or not block.index.is_file():
                records = [
                    produce(i) for i in range(block.first, block.first + block.count)
                ]
                rows = [row for row, _ in records]
                validate_rows(block, rows)
                names = sorted(records[0][1])
                if any(sorted(record) != names for _, record in records):
                    raise ValueError("inconsistent fields")
                arrays = {
                    k: np.stack([record[k] for _, record in records]) for k in names
                }
                self.check(arrays, block.count)
                buf = io.BytesIO()
                np.savez_compressed(buf, **arrays)
                blob = buf.getvalue()
                save(block.payload, blob)
                record = metadata(signature, block, blob, rows)
                save(block.index, record)
                key = digest(record)
            else:
                _, _, key = block.load(signature, self.check)
            keys.append(key)
            if progress:
                progress(block.first + block.count, perf_counter() - start)
        meta = canonical(dict(recipe=self.recipe, chunks=keys))
        save(self.manifest, meta)
        return digest(meta)

    def inventory(self):
        if self.recipe_file.read_bytes() != canonical(self.recipe):
            raise ValueError("source or experiment identities changed")
        raw = self.manifest.read_bytes()
        keys = parse(raw)["chunks"]
        if (
            type(keys) is not list
            or len(keys) != len(list(self.blocks()))
            or any(type(x) is not str or len(x) != 64 for x in keys)
            or raw != canonical(dict(recipe=self.recipe, chunks=keys))
        ):
            raise ValueError("invalid experiment manifest")
        return keys, digest(raw)

    def read(self, *, index=None):
        if index is not None:
            natural(index, 0, self.recipe["groups"] - 1)
        keys, _ = self.inventory()
        signature = self.key
        for block, key in zip(self.blocks(), keys, strict=True):
            if (
                index is not None
                and not block.first <= index < block.first + block.count
            ):
                continue
            rows, arrays, _ = block.load(signature, self.check, expected=key)
            for j, row in enumerate(rows):
                if index is None or row["index"] == index:
                    yield row, {k: v[j] for k, v in arrays.items()}
