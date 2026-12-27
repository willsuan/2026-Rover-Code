"""Parse BCO-DMO 3296 and verify sample identities, coverage and measurement units."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SOURCE = "https://www.bco-dmo.org/dataset/3296"
DOWNLOAD = "https://datadocs.bco-dmo.org/dataset/3296/file/6YYMwQkhPYVV2r/CDOM.csv"
SHA256 = "ffdc3bc890fc415b03843489c6de33e1983a4330d6987c9bb1ab52f3712fff95"
CAMPAIGNS = ("Atchafalaya", "Mississippi_Plume")
HEADER = "Location_ID,PI_name,Sta_name,date,year,month,lat,lon,time,depth,temp,sal,DO,DOC,Wavelength,a_lambda"
N_BANDS = 451


@dataclass(frozen=True)
class Coastal:
    campaign: np.ndarray
    station: np.ndarray
    dates: np.ndarray
    salinity: np.ndarray
    curves: np.ndarray
    doc: np.ndarray


def records_from_text(text):
    """One optical vector per unique campaign and station. Preserve source precision."""
    reader = csv.DictReader(StringIO(text))
    if reader.fieldnames != HEADER.split(","):
        raise ValueError("Expected the BCO-DMO 3296 columns")
    fields = reader.fieldnames[:-2]
    spectra = {}
    for r in reader:
        if None in r or r["Location_ID"] not in CAMPAIGNS or not r["Sta_name"]:
            raise ValueError("Unknown sample or malformed row")
        key = (r["Location_ID"], r["Sta_name"])
        metadata = tuple(r[c] for c in fields)
        saved, axis = spectra.setdefault(key, (metadata, {}))
        if saved != metadata:
            raise ValueError("Inconsistent sample metadata")
        band = int(r["Wavelength"])
        if not 250 <= band <= 750 or band in axis:
            raise ValueError("Invalid or repeated wavelength")
        axis[band] = float(r["a_lambda"])
    if not spectra:
        raise ValueError("Empty optical archive")
    records = []
    for (location, station), (metadata, axis) in spectra.items():
        if len(axis) != 501:
            raise ValueError("Expected a complete integer grid at 250–750 nm")
        sample = dict(zip(fields, metadata))
        curves = [axis[k] for k in range(250, 701)]
        # Already Napierian m⁻¹ according to the publisher. No re-normalization.
        if not all(map(math.isfinite, curves)):
            raise ValueError("Non-finite optical coefficient")
        carbon = float(sample["DOC"]) * 0.012011
        salinity = float(sample["sal"])
        if carbon < 0 or math.isinf(carbon) or math.isinf(salinity):
            raise ValueError("Invalid reference result or salinity")
        records.append((location, station, sample["date"], salinity, curves, carbon))
    return records


def parse(text):
    import numpy as np

    return Coastal(*(np.asarray(c) for c in zip(*records_from_text(text))))


def verified_text(path: Path):
    """Allow the standard-library browser builder to use the same pinned source."""
    if path.stat().st_size > 15_000_000:
        raise ValueError("Expected unchanged CDOM.csv")
    source = path.read_bytes()
    if sha256(source).hexdigest() != SHA256:
        raise ValueError("Expected unchanged CDOM.csv from the 21 June 2011 release")
    return source.decode("utf8")


def read(path: Path):
    import numpy as np

    data = parse(verified_text(path))
    if data.curves.shape != (245, N_BANDS) or len(np.unique(data.curves, axis=0)) != 245:
        raise ValueError("Expected 245 different spectra")
    for name, n, count in zip(CAMPAIGNS, (47, 198), (37, 197)):
        mask = data.campaign == name
        if mask.sum() != n or np.isfinite(data.doc[mask]).sum() != count:
            raise ValueError("Unexpected campaign counts")
    return data


def processing_check(curves):
    """A single real exponential cannot change its direction of monotonicity."""
    import numpy as np

    delta = np.diff(curves, axis=1)
    # Every coefficient is published with four decimals. Use a ten-unit margin.
    turns = (delta.max(axis=1) > 0.001) & (delta.min(axis=1) < -0.001)
    return {
        "spectra": len(curves),
        "both_rises_and_falls_over_0.001": int(turns.sum()),
        "negative_coefficients": int((curves < 0).sum()),
        "curves_with_negatives": int((curves < 0).any(axis=1).sum()),
    }
