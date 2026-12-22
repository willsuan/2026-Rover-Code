"""Feed the native implementation generated cases from the Python reference."""

import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "ros2_ws/src/rover_replay")
)
from rover_replay.wire import Contract, Frame, Source, Kind, CRC, BODY  # noqa: E402
import zlib  # noqa: E402


def main(binary):
    g = Contract(6001, 6, 1, Source.NAV, 1000, 5000, -13, 2, 30, 5500)
    rng = random.Random(6001)
    expected = []
    lines = []
    for i in range(25000):
        now = rng.randint(990, 5050)
        after = rng.randint(1000, max(1000, now)) if i % 5 == 0 else 1020
        last = rng.randint(0, 49)
        kind = rng.choice(list(Kind))
        frame = Frame(
            kind,
            g.session + (i % 37 == 0),
            g.boot + (i % 41 == 0),
            g.generation + (i % 111 == 0),
            rng.randint(1, 50),
            now + rng.randint(-150, 33),
            rng.randint(1, 150),
            Source.NAV if i % 29 else Source.ALIGN,
            rng.randint(-1200, 1200) if kind == Kind.DRIVE else 0,
            rng.randint(-1800, 1800) if kind == Kind.DRIVE else 0,
        )
        raw = bytearray(frame.encode())
        if i % 4 == 0:
            raw[rng.randrange(len(raw))] ^= rng.randint(1, 255)
            if i % 8 == 0:
                raw[BODY.size :] = CRC.pack(zlib.crc32(raw[: BODY.size]))
        try:
            f = Frame.decode(raw)
        except ValueError:
            result = "invalid"
        else:
            try:
                result = str(g.deadline(f, now, last, after=after))
            except ValueError:
                result = "-1"
        lines.append(f"{raw.hex()} {now} {after} {last}\n")
        expected.append(result)
    got = subprocess.run(
        [binary, "--compare"],
        input="".join(lines),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    if got != expected:
        i = next(
            i for i in range(len(expected)) if i >= len(got) or got[i] != expected[i]
        )
        raise SystemExit(f"mismatch at {i} for {lines[i]}")
    print(f"{len(got)} matching codec and window decisions")


if __name__ == "__main__":
    main(sys.argv[1])
