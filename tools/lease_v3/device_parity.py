"""Compare complete readbacks after each operation, including quiet periods."""

import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/rover_replay")
)
from rover_replay.guard import Report, VirtualSink, _Write  # noqa: E402

STATES = (
    "boot",
    "await_input",
    "eligible",
    "device_expired",
    "device_rejected",
    "device_clock",
    "inhibited",
)


def traces(seed=671005):
    rng = random.Random(seed)
    for n in range(5000):
        now = rng.randint(0, 1000)
        yield ("B", now)
        gen = rng.randint(1, 20)
        closes = now + rng.randint(200, 1100)
        yield ("A", now, gen, closes, now + rng.randint(50, 150))
        seq = 0
        for j in range(10):
            now += rng.randint(2, 22)
            stamp = now - rng.randint(0, 2)
            if not seq or rng.random() < 0.4:
                seq += rng.randint(1, 3)
                v, w = rng.randint(-1200, 1200), rng.randint(-1800, 1800)
                src = min(stamp + rng.randint(60, 150), closes)
            expiry = min(src, stamp + 40)
            row = ["W", now, gen, seq, v, w, expiry, src, stamp]
            if j == n % 10:
                change = n // 10 % 14
                if change == 0:
                    yield ("X", now)
                elif change == 1:
                    yield ("R", now + 40)
                    now += 40
                    row[1] = now
                elif change == 2:
                    yield ("R", now - 25)
                elif change == 3:
                    yield ("A", now, gen + 1, closes, now + 40)
                elif change == 4:
                    row[8] = now + 1
                elif change == 5:
                    row[3] = max(0, seq - 1)
                elif change == 6:
                    row[4] += 1
                elif change == 7:
                    row[7] += 1
                elif change == 8:
                    row[2] = gen + 1
                elif change == 9:
                    row[6] = stamp + 41
                elif change == 10:
                    row[6] = now
                elif change == 11:
                    row[5] = -1801
                elif change == 12:
                    row[4] = 1201
            yield tuple(row)
            yield ("R", now)
        now += 1
        yield ("X", now)
        yield ("A", now, gen, now + 500, now + 70)
        yield ("A", now + 1, gen + 1, now + 500, now + 70)
        yield ("W", now + 2, gen + 1, 1, 1200, -1800, now + 42, now + 120, now + 2)
        yield ("R", now + 41)
        yield ("R", now + 42)


def run(binary):
    sink = VirtualSink()
    counts = Counter()
    expected = []
    messages = []
    for event in traces():
        messages.append(" ".join(map(str, event)) + "\n")
        op, now, *args = event
        ok = True
        if op == "B":
            sink = VirtualSink()
        elif op == "A":
            generation, closes, first_by = args
            try:
                sink.arm(now, generation, closes=closes, first_by=first_by)
            except ValueError:
                ok = False
        elif op == "W":
            sink.apply(now, _Write(Report(*args[:5], "eligible"), *args[5:]))
        elif op == "X":
            sink.inhibit("inhibited")
        r = sink.read(now)
        counts[r.reason] += 1
        expected.append(
            f"{int(ok)} {STATES.index(r.reason)} {r.generation} {r.sequence} {r.mm_s} {r.mrad_s} {r.expires}"
        )
    got = subprocess.run(
        [binary, "--compare"],
        input="".join(messages),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if len(expected) != len(got) or set(counts) != set(STATES):
        raise ValueError((len(expected), len(got), counts))
    for i, (want, actual) in enumerate(zip(expected, got)):
        if want != actual:
            raise ValueError((i, messages[i], want, actual))
    print(f"{len(got)} matching observations {dict(counts)}")


if __name__ == "__main__":
    run(sys.argv[1])
