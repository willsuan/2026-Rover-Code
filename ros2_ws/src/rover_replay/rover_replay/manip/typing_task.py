"""Explicit hands-off attempt with measured switch and display acknowledgment."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from ..clock import Stamp
from ..records import natural
from .keyboard import Registration, KEYS


@dataclass(frozen=True, slots=True)
class Stroke:
    stamp: Stamp
    sequence: int
    index: int
    pressed: tuple[str, ...]
    released: bool
    display: str


class Typing:
    """Restart always creates a new attempt, with a confirmed empty display."""

    def __init__(self, code: str, epoch: int, *, announced: bool, display: str):
        if (
            not isinstance(code, str)
            or not re.fullmatch("[A-Z]{3,6}", code)
            or announced is not True
            or display != ""
        ):
            raise ValueError("attempt_start")
        self.code = code
        self.epoch = natural(epoch, 1)
        self.result = ""
        self.phase = "aim"
        self.reason = ""
        self._last_seq = 0
        self._witness = 0
        self._aim = None
        self._last = -1

    def abort(self, reason):
        if self.phase not in ("verified", "aborted"):
            self.phase = "aborted"
            self.reason = reason

    def _check(self, ms, expected):
        if type(ms) is not int or ms < 0 or ms < self._last or self.phase != expected:
            self.abort("sequence")
            raise ValueError("sequence")
        self._last = ms

    def aim(self, ms: int, reg: Registration):
        self._check(ms, "aim")
        try:
            reg.validate(ms, self.epoch, self._last_seq)
        except (AttributeError, TypeError, ValueError):
            self.abort("registration")
            raise
        self._last_seq = reg.seq
        self._aim = reg.panel
        self.phase = "transit"
        return self._aim.goal(self.code[len(self.result)])

    def reobserve(self, ms: int, reg: Registration):
        self._check(ms, "transit")
        try:
            reg.validate(ms, self.epoch, self._last_seq)
            if (
                max(
                    math.dist(reg.panel.point(p), self._aim.point(p))
                    for p in KEYS.values()
                )
                > 0.0014
            ):
                raise ValueError("panel_moved")
        except (AttributeError, TypeError, ValueError):
            self.abort("registration")
            raise
        self._last_seq = reg.seq
        self.phase = "press"

    def retreat(self, ms: int):
        self._check(ms, "press")
        self._retreated = ms
        self.phase = "witness"

    def confirm(self, ms: int, stroke: Stroke):
        self._check(ms, "witness")
        try:
            if (
                stroke.stamp.age(ms, self.epoch) >= 60
                or natural(stroke.sequence, 1) <= self._witness
                or natural(stroke.index) != len(self.result)
                or stroke.stamp.ms < self._retreated
                or stroke.pressed != (self.code[len(self.result)],)
                or stroke.released is not True
                or stroke.display != self.code[: len(self.result) + 1]
            ):
                raise ValueError("unconfirmed_stroke")
        except (AttributeError, TypeError, ValueError):
            self.abort("witness")
            raise
        self.result = stroke.display
        self._witness = stroke.sequence
        self.phase = "verified" if self.result == self.code else "aim"
