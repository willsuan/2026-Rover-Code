"""Read only the pinned numeric buffers from the six public DRIVE tables.

No pandas or pickle deserialization. The reader recognizes the original files
by byte digest before examining any opcodes. It never evaluates the opcodes.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from pickletools import genops

import numpy as np


# Short local names or the original *_dataframe.pkl names both work.
SOURCES = {
    "hd2_snow": (
        618,
        "1bb0ac2903fac28268682a627b3a613e33bd769246bdbe961ff2c49add785f8d",
    ),
    "hd2_tile": (
        633,
        "5ec4479a8bd427b886a039eaff32054494a5b67face30925cebe3609f844f539",
    ),
    "husky_snow": (
        603,
        "433c147d3c6e4350d0f7658f2cd330c1489b4030ace0cc6398f0bc07cc24148b",
    ),
    "husky_tile": (
        399,
        "37e261b60ed18ed46840694d7737c02dd1adb31f2bdad502ab3f5aba8373dd4f",
    ),
    "warthog_gravel": (
        360,
        "be96de3c753b572075b91cafcd6ec117fa408171b9ee80fdc576dccc9a6b4060",
    ),
    "warthog_ice": (
        591,
        "049209add3ff04fb0e6d441d2fe6cc7a8146c3f411f69eef157d798b25e024d9",
    ),
}
COLUMNS = "afeff83a83c57dcd70e8822fb403207eec6b5fc6dcef72cbd4c8eac64dea300b"
PLACEMENT = "ab09f24768257eef36846d6f52396d31d966ea472251191a4c019ffdd8613643"
SETS = ("fit", "dev", "calibration", "test")
STEPS = 40
DT = 0.05


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def columns(path, name):
    rows, expected = SOURCES[name]
    if path.stat().st_size > 10_000_000:
        raise ValueError("unexpected input size")
    raw = path.read_bytes()
    if sha256(raw) != expected:
        raise ValueError(f"unrecognized DRIVE table for {name}")
    buffers = []
    labels = []
    for op, value, _ in genops(raw):
        if op.name == "BYTEARRAY8":
            buffers.append(value)
        elif op.name == "SHORT_BINUNICODE":
            labels.append(value)
    headers = labels[labels.index("init_icp_x") : labels.index("name")]
    if (
        len(buffers) != 322
        or sha256(buffers[1]) != PLACEMENT
        or sha256("\n".join(headers).encode()) != COLUMNS
    ):
        raise ValueError("unrecognized DRIVE layout")
    # This block alone holds all wheel, command and relative pose fields.
    positions = np.frombuffer(buffers[1], "<i8")
    values = np.frombuffer(buffers[0], "<f8").reshape(1138, rows)
    return {headers[i]: v for i, v in zip(positions, values, strict=True)}


def partition(rows):
    """Partition in chronological six-second blocks and purge each boundary."""
    if type(rows) is not int or rows < 120 or rows % 3:
        raise ValueError("incomplete or insufficient maneuvers")
    groups = rows // 3
    boundaries = [groups * pct // 100 for pct in (55, 68, 80)]
    part = np.full(groups, "purged", dtype="<U11")
    for key, a, b in zip(
        SETS, [-1, *boundaries], [*boundaries, groups + 1], strict=True
    ):
        part[a + 1 : b - 1] = key
    return part.repeat(3)


@dataclass(frozen=True)
class Query:
    commands: np.ndarray  # B x 40 x 2, angular requests in rad/s
    initial: np.ndarray  # B x 2, first measured wheel rates


@dataclass(frozen=True)
class Windows:
    name: str
    row: np.ndarray
    query: Query
    wheel: np.ndarray
    path: np.ndarray  # B x 41 x 3, local ICP at 0:39 and released endpoint

    @property
    def target(self):
        return self.path[:, -1]

    def take(self, mask):
        return Windows(
            self.name,
            self.row[mask],
            Query(self.query.commands[mask], self.query.initial[mask]),
            self.wheel[mask],
            self.path[mask],
        )


def load(folder, name):
    rows = SOURCES[name][0]
    source = Path(folder) / f"{name}_dataframe.pkl"
    if not source.is_file():
        source = Path(folder) / f"{name}.pkl"
    cols = columns(source, name)
    ids = np.arange(rows)
    if (
        not np.array_equal(cols["calib_step"][1::3], ids[1::3] // 3)
        or not np.array_equal(cols["transitory_state_mask"], ids % 3 == 0)
        or not np.array_equal(cols["steady_state_mask"], ids % 3 != 0)
    ):
        raise ValueError("unexpected maneuver order")

    def stack(*keys):
        return np.stack(
            [np.stack([cols[f"{k}_{t}"] for t in range(STEPS)], axis=1) for k in keys],
            axis=-1,
        )

    actions = stack("cmd_left", "cmd_right")
    wheels = stack("left_wheel_vel", "right_wheel_vel")
    track = stack("icp_x", "icp_y", "icp_yaw")
    last = np.stack([cols["gt_icp_" + k] for k in ("x", "y", "yaw")], axis=-1)
    path = np.concatenate((track, last[:, None, :]), axis=1)
    path[..., 2] = np.unwrap(path[..., 2], axis=1)
    if not all(np.isfinite(x).all() for x in (actions, wheels, path)):
        raise ValueError("missing drive sample")
    if not np.allclose(path[:, 0], 0, atol=1e-7):
        raise ValueError("relative pose origin")
    # Keep an independent copy. Forecasting code gets no view onto future labels.
    return Windows(name, ids, Query(actions, wheels[:, 0].copy()), wheels, path)


def split(data):
    parts = partition(SOURCES[data.name][0])
    return {k: data.take(parts[data.row] == k) for k in SETS}


def inventory(data):
    n = len(data.row)
    parts = split(data)
    partial = partition(n)
    commands = {}
    for part, batch in parts.items():
        pairs = batch.query.commands.reshape(-1, 2)
        commands[part] = {tuple(a) for a in pairs if np.any(a != 0)}
    duplicates = {
        a + "_" + b: len(commands[a] & commands[b])
        for i, a in enumerate(SETS)
        for b in SETS[i + 1 :]
    }
    return dict(
        sha256=SOURCES[data.name][1],
        groups=n // 3,
        rows={part: int((partial == part).sum()) for part in (*SETS, "purged")},
        overlapping_nonzero_command_pairs=duplicates,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    summary = {name: inventory(load(args.folder, name)) for name in SOURCES}
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
