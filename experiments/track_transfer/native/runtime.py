"""NumPy-only host adapter. Load a verified numerical package once per process."""

from __future__ import annotations
from dataclasses import dataclass
import io
from pathlib import Path
import zipfile
import numpy as np

from rover_replay.records import digest

KINDS = ("teacher", "inertial")
FIT = ("lag", "persistence", "plant", "bank")
NETWORK = tuple(
    path + "." + field
    for path in (
        "encoder.body.0",
        "encoder.body.2",
        "encoder.project.0",
        "encoder.project.1",
        "start.0",
        "start.2",
        "rate.0",
        "rate.2",
    )
    for field in ("weight", "bias")
) + tuple(
    "gru." + p + "_" + q + "_l0" for p in ("weight", "bias") for q in ("ih", "hh")
)
LIMIT = 1_000_000


@dataclass(frozen=True)
class Forecast:
    pose: np.ndarray
    prior: np.ndarray
    spread: np.ndarray
    updates: int


@dataclass(frozen=True)
class Reader:
    name: str
    engine: object

    def __call__(self, history, control, *, share=True):
        """A single [10,8] observation and up to 128 [T,2] proposals."""
        if type(share) is not bool:
            raise ValueError("share must be an explicit boolean")
        for values in (history, control):
            if (
                type(values) is not np.ndarray
                or values.dtype != np.float64
                or not values.flags.c_contiguous
            ):
                raise ValueError("expected contiguous double precision inputs")
        return Forecast(*self.engine.forecast(history, control, share))


def unpack(blob, expected, selection, name):
    if name not in KINDS or len(blob) > LIMIT or digest(blob) != expected:
        raise ValueError("unknown motion package")
    keys = set(FIT) | {"id"} | {str(i) + "." + k for k in NETWORK for i in range(3)}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if (
            len(z.infolist()) != len(keys)
            or set(z.namelist()) != {k + ".npy" for k in keys}
            or sum(a.file_size for a in z.infolist()) > LIMIT
        ):
            raise ValueError("unexpected parameter archive")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        tag = z["id"]
        if (
            tag.dtype != np.uint8
            or tag.shape != (34,)
            or tag[0] != 1
            or tag[1] != KINDS.index(name)
            or tag[2:].tobytes().hex() != selection
        ):
            raise ValueError("package, method or motion selection changed")
        prior = {k: z[k] for k in FIT}
        nets = tuple({k: z[str(i) + "." + k] for k in NETWORK} for i in range(3))
    return prior, nets


def load(path: Path, expected, selection, name, *, math="standard"):
    import _recorded_motion as native

    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("invalid motion file")
    prior, nets = unpack(path.read_bytes(), expected, selection, name)
    if math not in ("standard", "rational"):
        raise ValueError("activation backend")
    kernel = native.Standard if math == "standard" else native.Rational
    return Reader(name, kernel(prior, nets, name == "teacher"))
