"""Closed replay profile, canonical run journal and immutable local artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value
    ):
        raise ValueError("expected a short identifier")
    return value


def natural(value: int, minimum: int = 0, maximum: int = 2**63 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"expected integer from {minimum} through {maximum}")
    return value


def finite(*values: float) -> bool:
    return all(type(v) in (int, float) and abs(v) < math.inf for v in values)


def canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate key {k}")
        result[k] = v
    return result


def parse(data: bytes | str) -> Any:
    obj = json.loads(data, object_pairs_hook=_unique)
    canonical(obj)  # Also refuse non-finite literals, e.g. 1e999.
    return obj


def seal(path: Path, raw: bytes) -> bool:
    """Publish one complete file. Exact replays are idempotent, conflicts are errors."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != raw:
                    raise ValueError(f"immutable artifact conflict at {path}")
                return False
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            return True
        finally:
            temp.unlink(missing_ok=True)


WRITERS = {
    "map_to_odom": "global_filter",
    "odom_to_base": "local_filter",
    "left_optical": "fixture_rig",
    "joint_feedback": "virtual_encoders",
    "decision": "policy",
    "applied": "virtual_device",
    "arrival": "executive",
}


@dataclass(frozen=True, slots=True)
class Profile:
    period_ms: int
    intent_ms: int
    coverage_ms: int
    observation_ms: int
    sync_error_ms: int
    sha256: str

    @classmethod
    def read(cls, data: bytes | None = None) -> Profile:
        if data is None:
            data = (
                files("rover_replay")
                .joinpath("profiles", "laptop-v1.json")
                .read_bytes()
            )
        obj = parse(data)
        fixed = dict(
            version=1,
            profile="laptop-v1",
            clock="virtual_ms",
            sink="model",
            map="local-enu-v1",
            calibration="fixture-v1",
            writers=WRITERS,
        )
        if not isinstance(obj, dict):
            raise ValueError("profile must be a mapping")
        limits = {
            "period_ms": (20, 20),
            "intent_ms": (21, 150),
            "coverage_ms": (21, 100),
            "observation_ms": (21, 200),
            "sync_error_ms": (0, 2),
        }
        if set(obj) != set(fixed) | set(limits) or any(
            canonical(obj[k]) != canonical(v) for k, v in fixed.items()
        ):
            raise ValueError("unknown profile, clock, calibration, sink or writer")
        return cls(
            **{k: natural(obj[k], *limits[k]) for k in limits},
            sha256=digest(canonical(obj)),
        )


@dataclass(frozen=True, slots=True)
class Run:
    run_id: str
    epoch: int
    seed: int
    owner: str
    profile_sha256: str

    def __post_init__(self):
        identifier(self.run_id)
        identifier(self.owner)
        natural(self.epoch, 1)
        natural(self.seed, 0, 2**32 - 1)
        if not re.fullmatch("[0-9a-f]{64}", self.profile_sha256):
            raise ValueError("invalid profile hash")


class Journal:
    """Event time is local decision time. Source stamps belong in the payload."""

    def __init__(self, run: Run):
        self.run = run
        self._rows = [canonical({"v": 1, "scope": "offline", **asdict(run)})]
        self._last_ms = -1
        self._seq: dict[str, int] = {}
        self._ids: set[str] = set()

    def emit(self, ms: int, source: str, kind: str, payload: dict, refs=()) -> str:
        if natural(ms) < self._last_ms:
            raise ValueError("start a new epoch after a clock rewind")
        identifier(source)
        identifier(kind)
        refs = tuple(refs)
        if not set(refs) <= self._ids or len(refs) != len(set(refs)):
            raise ValueError(
                "evidence must refer to distinct earlier events in this run"
            )
        if not isinstance(payload, dict):
            raise ValueError("payload must be a mapping")
        seq = self._seq.get(source, 0) + 1
        event_id = f"{self.run.run_id}/{self.run.epoch}/{source}/{seq}"
        raw = canonical(
            dict(
                id=event_id,
                ms=ms,
                source=source,
                seq=seq,
                kind=kind,
                refs=refs,
                data=payload,
            )
        )
        self._rows.append(raw)
        self._seq[source] = seq
        self._last_ms = ms
        self._ids.add(event_id)
        return event_id

    def data(self) -> bytes:
        body = b"\n".join(self._rows) + b"\n"
        return (
            body
            + canonical({"events": len(self._rows) - 1, "sha256": digest(body)})
            + b"\n"
        )

    @classmethod
    def check(cls, raw: bytes, profile: Profile) -> Journal:
        lines = raw.splitlines()
        if len(lines) < 2:
            raise ValueError("incomplete journal")
        hdr = parse(lines[0])
        if not isinstance(hdr, dict) or set(hdr) != {
            "v",
            "scope",
            "run_id",
            "epoch",
            "seed",
            "owner",
            "profile_sha256",
        }:
            raise ValueError("invalid header")
        if hdr.pop("v", None) != 1 or hdr.pop("scope", None) != "offline":
            raise ValueError("unknown journal")
        run = Run(**hdr)
        if run.profile_sha256 != profile.sha256:
            raise ValueError("profile mismatch")
        result = cls(run)
        for line in lines[1:-1]:
            event = parse(line)
            if (
                not isinstance(event, dict)
                or set(event) != {"ms", "id", "source", "seq", "kind", "data", "refs"}
                or not isinstance(event["refs"], list)
                or not all(isinstance(r, str) for r in event["refs"])
            ):
                raise ValueError("invalid event")
            result.emit(
                event["ms"],
                event["source"],
                event["kind"],
                event["data"],
                event["refs"],
            )
        if raw != result.data():
            raise ValueError("journal count, content or sequence mismatch")
        return result
