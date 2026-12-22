"""In-memory bus contention experiment. The unit is a dimensionless mock demand."""

from __future__ import annotations

from dataclasses import dataclass

from .records import identifier, natural, finite


@dataclass(frozen=True, slots=True)
class Port:
    device: str
    slot: int
    owner: str
    frequency_hz: int

    def __post_init__(self):
        identifier(self.device)
        identifier(self.owner)
        natural(self.slot, 0, 15)
        natural(self.frequency_hz, 1, 100000)


@dataclass(frozen=True, slots=True)
class Batch:
    owner: str
    generation: int
    sequence: int
    issued_ms: int
    expires_ms: int
    demands: tuple[tuple[str, int, float], ...]


class MockBus:
    """Atomic virtual updates. There is no route to a device.

    The broker has one immutable owner per slot and one frequency per device.
    A simulated shared-bus failure invalidates *all* users until a new epoch.
    Zero means inhibited in this experiment, with no implication for a real arm.
    """

    def __init__(self, ports: tuple[Port, ...]):
        self._table = {}
        self._rates = {}
        self._owners = {}
        for p in ports:
            key = (p.device, p.slot)
            if (
                key in self._table
                or self._rates.setdefault(p.device, p.frequency_hz) != p.frequency_hz
            ):
                raise ValueError("duplicate channel or shared clock conflict")
            self._table[key] = p.owner
            self._owners.setdefault(p.owner, set()).add(key)
        if not self._table:
            raise ValueError("no owners")
        self._highest = {}
        self._active = {}
        self._opened = {}
        self._written = {}
        self._last = -1
        self.fault = False

    def _advance(self, now):
        if natural(now) < self._last:
            self.fail()
        self._last = now
        for owner, batch in list(self._written.items()):
            if now >= batch.expires_ms:
                self.inhibit(owner)

    def inhibit(self, owner):
        self._active.pop(owner, None)
        self._written.pop(owner, None)

    def fail(self):
        self.fault = True
        self._active.clear()
        self._written.clear()

    def arm(self, now: int, owner: str, generation: int):
        self._advance(now)
        if (
            self.fault
            or owner not in self._owners
            or owner in self._active
            or natural(generation, 1) <= self._highest.get(owner, 0)
        ):
            raise ValueError("no new virtual permit")
        self._highest[owner] = self._active[owner] = generation
        self._opened[owner] = now

    def submit(self, now: int, batch: Batch):
        self._advance(now)
        if self.fault or batch.owner not in self._active:
            raise ValueError("bus inhibited")
        previous = self._written.get(batch.owner)
        try:
            if type(batch.demands) is not tuple or any(
                type(row) is not tuple for row in batch.demands
            ):
                raise ValueError("immutable channel cohort required")
            keys = {(device, slot) for device, slot, _ in batch.demands}
            if (
                natural(batch.generation, 1) != self._active[batch.owner]
                or natural(batch.sequence, 1) <= (previous.sequence if previous else 0)
                or not (
                    self._opened[batch.owner]
                    < natural(batch.issued_ms)
                    <= now
                    < natural(batch.expires_ms)
                    <= batch.issued_ms + 40
                )
                or (previous is not None and previous.issued_ms >= batch.issued_ms)
                or len(keys) != len(batch.demands)
                or keys != self._owners[batch.owner]
                or any(
                    type(slot) is not int or not finite(x) or abs(x) > 1
                    for _, slot, x in batch.demands
                )
            ):
                raise ValueError("invalid atomic cohort, expiry or sequence")
        except (ValueError, TypeError):
            self.inhibit(batch.owner)
            raise
        self._written[batch.owner] = batch

    def read(self, now: int) -> dict[tuple[str, int], float]:
        self._advance(now)
        result = dict.fromkeys(self._table, 0.0)
        for batch in self._written.values():
            result.update({(d, i): x for d, i, x in batch.demands})
        return result
