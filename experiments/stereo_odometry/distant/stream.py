"""Incremental camera correction with no retroactive pose changes."""

from __future__ import annotations

from . import angles, observations


class Reader:
    """Receive one conditioned pair and its *unmodified* camera step at a time."""

    def __init__(self, name):
        self.family, self.gain = angles.TRIALS[name]
        self.window = observations.Window()
        self.aborted = False

    def step(self, stamp_us, pair, delta):
        if self.aborted:
            raise ValueError("aborted angular reader")
        self.aborted = True
        event = self.window.update(stamp_us, pair, delta)
        decision = None
        if event is not None:
            _, _, pose, tracks, _, _ = event
            decision = angles.solve(tracks, pose, self.family)
        out = angles.corrected(delta, decision, self.gain)
        self.aborted = False
        return out, decision
