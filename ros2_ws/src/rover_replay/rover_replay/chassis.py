"""Model-only command handoff shared by the virtual plant and recorded playback."""

from __future__ import annotations

from dataclasses import replace

from .broker import Batch, MockBus, Port
from .drive import Geometry, channels
from .route_policy import RoutePolicy, Inputs


class Chassis:
    def __init__(self, policy: RoutePolicy):
        self.policy = policy
        self.bus = MockBus(tuple(Port("sim", i, "base", 50) for i in range(4)))
        self.bus.arm(0, "base", policy.generation)
        self.geom = Geometry()
        self.interlocked = False
        self._opened = 0

    def update(
        self,
        ms: int,
        data: Inputs,
        suspended: bool = False,
        injection: str | None = None,
    ):
        if injection is not None:
            self.policy.journal.emit(ms, "fixture", "injection", dict(kind=injection))
            if injection == "bus":
                self.bus.fail()
        if data.external_stop:
            # Independent virtual stop path. The application need not wake
            # to revoke the applied value in this fixture.
            self.interlocked = True
            self.policy.gate.revoke("global_stop")
            self.bus.inhibit("base")
        if self.interlocked and not data.external_stop:
            data = replace(data, external_stop=True)
        if suspended:
            report = self.policy.gate.sink.read(ms)
        else:
            report = self.policy.step(ms, data)
            if report.eligible:
                sides = self.geom.sides(report.mm_s * 0.001, report.mrad_s * 0.001)
                values = channels(*sides, (1, 1, 1, 1))
                self.bus.submit(
                    ms,
                    Batch(
                        "base",
                        report.generation,
                        ms + 1,
                        ms,
                        report.expires,
                        tuple(("sim", i, x / 1.2) for i, x in enumerate(values)),
                    ),
                )
            elif ms >= self._opened + 40:
                self.bus.inhibit("base")
        readback = self.bus.read(ms)
        left, right = readback["sim", 0] * 1.2, readback["sim", 2] * 1.2
        self.policy.journal.emit(
            ms,
            "model",
            "readback",
            dict(
                phase=self.policy.phase,
                requested=[report.mm_s, report.mrad_s],
                expires=report.expires,
                seq=report.sequence,
                decision=report.reason,
                applied=[left, right],
                suspended=suspended,
                scan_ms=data.scan.stamp.ms,
            ),
        )
        return report, left, right
