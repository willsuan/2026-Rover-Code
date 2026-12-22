"""Proposed v3 records, isolated from the team's v2 transport.

One entire record per function call. Integrity checks catch corrupt captures.
The trusted fixture supplies the peer binding and clock qualification separately.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum

from .records import natural


class Kind(IntEnum):
    OFFER = 1
    ACK = 2
    DRIVE = 3
    HEARTBEAT = 4
    STOP = 5
    RELEASE = 6


class Source(IntEnum):
    TELEOP = 1
    NAV = 2
    ALIGN = 3


BODY = struct.Struct(">2sBBQIIIQHhhBB")
CRC = struct.Struct(">I")
SIZE = BODY.size + CRC.size
MAX_TIME = 2**62 - 1


@dataclass(frozen=True, slots=True)
class Frame:
    kind: Kind
    session: int
    boot: int
    generation: int
    sequence: int
    generated_ms: int
    ttl_ms: int
    source: Source
    mm_s: int = 0
    mrad_s: int = 0

    def __post_init__(self):
        if not isinstance(self.kind, Kind) or not isinstance(self.source, Source):
            raise ValueError("unknown kind or source")
        natural(self.session, 1, 2**64 - 1)
        for n in (self.boot, self.generation, self.sequence):
            natural(n, 1, 2**32 - 1)
        natural(self.generated_ms, 0, MAX_TIME)
        natural(self.ttl_ms, 1, 150)
        if (
            type(self.mm_s) is not int
            or type(self.mrad_s) is not int
            or abs(self.mm_s) > 1200
            or abs(self.mrad_s) > 1800
        ):
            raise ValueError("outside fixture envelope")
        if self.kind != Kind.DRIVE and (self.mm_s or self.mrad_s):
            raise ValueError("unexpected payload")

    def encode(self) -> bytes:
        body = BODY.pack(
            b"RV",
            3,
            self.kind,
            self.session,
            self.boot,
            self.generation,
            self.sequence,
            self.generated_ms,
            self.ttl_ms,
            self.mm_s,
            self.mrad_s,
            self.source,
            0,
        )
        return body + CRC.pack(zlib.crc32(body))

    @classmethod
    def decode(cls, data: bytes) -> Frame:
        if len(data) != SIZE or CRC.unpack_from(data, BODY.size)[0] != zlib.crc32(
            data[: BODY.size]
        ):
            raise ValueError("length or checksum")
        magic, v, kind, session, boot, gen, seq, stamp, ttl, x, y, source, res = (
            BODY.unpack_from(data)
        )
        if magic != b"RV" or v != 3 or res:
            raise ValueError("unsupported version or flags")
        return cls(
            Kind(kind), session, boot, gen, seq, stamp, ttl, Source(source), x, y
        )


@dataclass(frozen=True, slots=True)
class Contract:
    """Local permission. The returning ACK must match this exact offer."""

    session: int
    boot: int
    generation: int
    source: Source
    opened: int
    closes: int
    offset_ms: int
    error_ms: int
    mapped_from: int
    mapped_until: int

    def __post_init__(self):
        self.offer()
        for n in (self.opened, self.closes, self.mapped_from, self.mapped_until):
            natural(n, 0, MAX_TIME)
        if not self.mapped_from <= self.opened < self.closes <= self.mapped_until:
            raise ValueError("unqualified permit window")
        if type(self.offset_ms) is not int or abs(self.offset_ms) > MAX_TIME:
            raise ValueError("unqualified clock offset")
        natural(self.error_ms, 0, 2)

    def offer(self) -> Frame:
        return Frame(
            Kind.OFFER,
            self.session,
            self.boot,
            self.generation,
            1,
            self.opened,
            150,
            self.source,
        )

    def deadline(
        self, frame: Frame, now: int, last_seq: int, *, after: int, ceiling: int = 150
    ) -> int:
        """Exclusive deadline in receiver time, accounting for both ends of uncertainty."""
        natural(now, 0, MAX_TIME)
        natural(after, 0, MAX_TIME)
        natural(last_seq, 0, 2**32 - 1)
        natural(ceiling, 1, 150)
        if (frame.session, frame.boot, frame.generation, frame.source) != (
            self.session,
            self.boot,
            self.generation,
            self.source,
        ):
            raise ValueError("peer")
        if frame.sequence <= last_seq:
            raise ValueError("sequence")
        if not self.opened <= now < self.closes:
            raise ValueError("permit")
        center = frame.generated_ms + self.offset_ms
        low, high = center - self.error_ms, center + self.error_ms
        if low <= max(self.opened, after) or low < self.mapped_from:
            raise ValueError("pre-grant")
        if high > now:
            raise ValueError("future")
        deadline = min(low + min(ceiling, frame.ttl_ms), self.closes, self.mapped_until)
        if now >= deadline:
            raise ValueError("expired")
        return deadline
