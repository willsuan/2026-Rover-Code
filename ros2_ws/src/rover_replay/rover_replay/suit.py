"""Ordered suit-event exercise for a marked surrogate on a virtual line.

No microphone, human detector, radio or motor interface. All ranges are to the
nearest edge of a virtual body. Only explicit device and confirmed sign events
can trigger a transition. Gesture and speech proposals remain observations.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict

from .clock import Stamp
from .manip.custody import Assignment, Transfer, Load
from .records import finite, identifier, natural

ORDER = Assignment(
    "field-tool", 1, "marked-tool", "tool-pad", "drop-zone", "parallel", 0.18
)


@dataclass(frozen=True, slots=True)
class Reading:
    stamp: Stamp
    seq: int
    subject: str
    distance_m: float
    radius_m: float
    target_still: bool
    base_still: bool
    camera: bool
    audio: bool
    linked: bool
    unique: bool
    clear: bool

    @property
    def near(self):
        return self.distance_m - self.radius_m

    @property
    def far(self):
        return self.distance_m + self.radius_m


@dataclass(frozen=True, slots=True)
class Signal:
    stamp: Stamp
    seq: int
    subject: str
    verb: str
    channel: str
    episode: str
    confirmations: int = 1


class Suit:
    """Fail closed on lost identity, observation gaps, unconfirmed load or intervention."""

    expected = {
        "await_follow": "follow",
        "await_stay": "stay",
        "staying": "fetch",
        "await_come": "come",
        "await_give": "give",
    }
    navigation = ("approach", "following", "returning")

    def __init__(self, episode, epoch, subject):
        self.episode = identifier(episode)
        self.subject = identifier(subject)
        self.epoch = natural(epoch, 1)
        self.phase = "monitor"
        self.reason = ""
        self.entered = 0
        self.sequence = 0
        self.signal_seq = 0
        self.last = -1
        self._capture = -1
        self._expires = None
        self._settled = None
        self._far_since = None
        self.transfer = Transfer(ORDER, epoch, grip="parallel", capacity_kg=0.25)
        self.history = []
        self.shadow = []
        self.accepted = []
        self._speed = 0.0

    @property
    def terminal(self):
        return self.phase in ("held", "verified")

    def _change(self, now, phase):
        self.history.append([now, self.phase, phase])
        self.phase = phase
        self.entered = now
        self._settled = None
        self._far_since = None
        self._speed = 0.0

    def abort(self, reason):
        if not self.terminal:
            self.reason = reason
            self.transfer.stop("episode_held")
            self._change(max(0, self.last), "held")

    def tick(self, now):
        if self.terminal:
            return 0.0
        if type(now) is not int or now < 0 or now < self.last:
            self.abort("clock")
            return 0.0
        self.last = now
        if self._expires is not None and now >= self._expires:
            self.abort("observation_gap")
        elif now - self.entered >= 90000:
            self.abort("timeout")
        elif self.transfer.tick(now) == "held":
            self.abort("custody_expired")
        return self._speed

    def _observe(self, now, x):
        if (
            not isinstance(x, Reading)
            or not isinstance(x.stamp, Stamp)
            or natural(x.seq, 1) <= self.sequence
            or x.stamp.ms <= self._capture
            or x.stamp.age(now, self.epoch) >= 80
        ):
            raise ValueError("old_reading")
        self.sequence = x.seq
        self._capture = x.stamp.ms
        self._expires = x.stamp.expires(80)
        if x.subject != self.subject or x.unique is not True:
            raise ValueError("identity")
        if any(v is not True for v in (x.camera, x.audio, x.linked, x.clear)):
            raise ValueError("monitor_lost")
        if (
            not finite(x.distance_m, x.radius_m)
            or not 0.02 <= x.radius_m <= 0.35
            or x.near < 1.50
            or type(x.base_still) is not bool
            or type(x.target_still) is not bool
        ):
            raise ValueError("proximity")
        if self.phase not in self.navigation and not x.base_still:
            raise ValueError("base_drift")
        if self.phase in ("await_stay", "await_give", "giving") and (
            not x.target_still or x.far > 3.0
        ):
            raise ValueError("lost_endpoint")
        if self.phase in ("fetching", "await_come") and (
            x.near < 20.0 or not x.target_still
        ):
            raise ValueError("remote_range")
        if x.target_still and x.near > 20.0 and x.base_still:
            if self._far_since is None:
                self._far_since = x.stamp.ms
        else:
            self._far_since = None

    def _command(self, now, x, s):
        if not isinstance(s, Signal) or not isinstance(s.stamp, Stamp):
            raise ValueError("signal")
        if s.channel in ("gesture", "speech"):
            self.shadow.append([now, s.channel, s.verb])
            return
        if s.episode != self.episode or s.subject != self.subject:
            raise ValueError("signal_identity")
        if (
            s.stamp.age(now, self.epoch) >= 100
            or s.stamp.ms < self.entered
            or natural(s.seq, 1) <= self.signal_seq
        ):
            raise ValueError("signal_time")
        if self.expected.get(self.phase) != s.verb or s.verb not in (
            "follow",
            "stay",
            "fetch",
            "come",
            "give",
        ):
            raise ValueError("signal_order")
        n = natural(s.confirmations, 1)
        if s.channel != "device" and not (
            s.verb == "follow" and s.channel == "sign" and n >= 3
        ):
            raise ValueError("signal_channel")
        if s.verb in ("fetch", "come") and (
            self._far_since is None or x.stamp.ms - self._far_since < 240
        ):
            raise ValueError("insufficient_range")
        if s.verb == "follow" and x.far > 3.0:
            raise ValueError("not_at_point")
        if s.verb == "come" and self.transfer.phase != "ready":
            raise ValueError("unconfirmed_carry")
        if s.verb == "give" and self.transfer.phase != "carrying":
            raise ValueError("unconfirmed_delivery")
        self.signal_seq = s.seq
        self.accepted.append(dict(ms=now, distance_m=x.distance_m, signal=asdict(s)))
        self._change(
            now,
            {
                "follow": "following",
                "stay": "staying",
                "fetch": "fetching",
                "come": "returning",
                "give": "giving",
            }[s.verb],
        )

    def _custody(self, now, x, action, sample):
        expected = {
            "fetching": ("identify", "approach", "close", "raising", "lift", "retain"),
            "await_come": ("retain",),
            "returning": ("depart",) if self.transfer.phase == "ready" else ("travel",),
            "await_give": ("travel",),
            "giving": ("arrive", "lowering", "lower", "opening", "release", "verify"),
        }.get(self.phase)
        if expected is None:
            if sample is not None or action is not None:
                raise ValueError("unexpected_load")
            return
        if (
            action not in expected
            or not isinstance(sample, Load)
            or sample.stationary_base is not x.base_still
            or abs(x.stamp.ms - sample.stamp.ms) > 15
        ):
            raise ValueError("custody_signal")
        result = self.transfer.apply(now, action, sample)
        if result == "held":
            raise ValueError("custody_lost")
        if self.phase == "fetching" and result == "ready":
            self._change(now, "await_come")
        if self.phase == "giving" and result == "verified":
            self._change(now, "verified")

    def update(self, now, x, signal=None, action=None, load=None):
        """Advance one synchronized observation. The return is a simulator hint."""
        self.tick(now)
        if self.terminal:
            return 0.0
        try:
            self._observe(now, x)
            if signal is not None:
                self._command(now, x, signal)
            self._custody(now, x, action, load)
            self._speed = 0.0
            if self.phase == "monitor":
                self._change(now, "approach")
            if self.phase in self.navigation:
                if self.phase == "returning" and self.transfer.phase != "carrying":
                    raise ValueError("carry")
                if x.target_still and x.base_still and x.far <= 3.0 and x.near >= 1.8:
                    if self._settled is None:
                        self._settled = x.stamp.ms
                    elif x.stamp.ms - self._settled >= 320:
                        self._change(
                            now,
                            {
                                "approach": "await_follow",
                                "following": "await_stay",
                                "returning": "await_give",
                            }[self.phase],
                        )
                else:
                    self._settled = None
                    self._speed = max(0.0, min(0.84, 0.92 * (x.near - 2.15)))
        except (ValueError, TypeError, AttributeError) as e:
            reason = str(e)
            self.abort(
                reason
                if reason.isidentifier() and len(reason) < 48
                else "invalid_event"
            )
        return self._speed

    def summary(self):
        return dict(
            phase=self.phase,
            reason=self.reason,
            transitions=self.history[:],
            accepted=self.accepted[:],
            shadow=self.shadow[:],
            custody=self.transfer.phase,
            possession=self.transfer.possession,
        )
