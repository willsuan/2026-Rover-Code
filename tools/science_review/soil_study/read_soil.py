"""Read the two data members of the published Zenodo release without running R."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np


RELEASE = "233e4b3869c184b1d601a9040bb7aa2c06d2a03b4c8d706a5e5892b051aef36f"
AXIS = np.arange(350, 2501)


@dataclass(frozen=True)
class Samples:
    field: np.ndarray
    point: np.ndarray
    wavelength: np.ndarray
    reflectance: np.ndarray
    carbon: np.ndarray


def read(path: Path) -> Samples:
    """Decode spc_mean only, with one ordered spectral vector per row."""
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != RELEASE:
            raise ValueError("expected Zenodo 10691695 version 1.0")
        with ZipFile(stream) as archive:
            metadata = archive.read("Zenodo_upload/Metadata.csv").decode("ascii")
            serialized = archive.read("Zenodo_upload/Spcdata")
    if (
        "Corg;soil organic C in the soil g/kg" not in metadata
        or "spc_mean;mean reflectance" not in metadata
    ):
        raise ValueError("unsupported source metadata")

    import rdata

    frame = rdata.parser.parse_data(serialized, extension=".rds").object
    attrs = rdata.conversion.convert(frame.attributes)
    columns = dict(zip(attrs["names"], frame.value, strict=True))

    def column(name):
        return np.asarray(rdata.conversion.convert(columns[name]))

    field = column("Field")
    point = column("Point").astype(int)
    carbon = column("Corg")
    key = set(zip(field, point, column("Depth"), column("Sampling"), strict=True))
    if len(key) != 386 or len(key) != len(carbon):
        raise ValueError("duplicate or missing sample visit")
    if len(set(zip(field, point))) != 188 or set(field) != set("ABCDEF"):
        raise ValueError("unexpected field or point IDs")
    reflectance = np.empty((len(carbon), len(AXIS)))
    names = AXIS.astype(str)
    if len(columns["wavelengths"].value) != len(carbon):
        raise ValueError("incomplete spectral rows")
    pairs = zip(columns["wavelengths"].value, columns["spc_mean"].value, strict=True)
    for i, (axis, table) in enumerate(pairs):
        # Each spc_mean row is a one-row R data.table with one column per nm.
        header = rdata.conversion.convert(table.attributes)["names"]
        if not np.array_equal(axis.value, AXIS) or not np.array_equal(header, names):
            raise ValueError("spectral column order differs from the recorded axis")
        reflectance[i] = [entry.value.item() for entry in table.value]
    if not np.isfinite(carbon).all() or not np.isfinite(reflectance).all():
        raise ValueError("incomplete observations")
    return Samples(field, point, AXIS.copy(), reflectance, carbon)
