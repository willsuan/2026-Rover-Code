"""Generated imagery and benign ambient telemetry for archive regression tests."""

from __future__ import annotations
import math
from pathlib import Path
import cv2 as cv
import numpy as np

from ..records import canonical, natural, digest, seal
from .quality import AZIMUTHS, ROLES, encode
from .archive import SCHEMA

RIG = dict(
    camera="terrain-rig",
    version="rectified-1",
    hfov_deg=104.0,
    marker_id=31,
    edge_m=0.040,
    geometry="level-rectified",
    width=480,
    height=288,
)


def landscape(seed, role, fault):
    """Rectified samples of one periodic terrain function, plus a local scale."""
    w, h = RIG["width"], RIG["height"]
    y, x = np.indices((h, w), dtype=np.float32)
    focal = 0.5 * (w - 1) / math.tan(math.radians(RIG["hfov_deg"] / 2))
    a = np.arctan((x - (w - 1) * 0.5) / focal)
    bearing = a + math.radians(AZIMUTHS.get(role, 0.0))
    v = (y - (h - 1) * 0.5) * np.cos(a) / focal
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, 2 * np.pi)
    ledge = (
        0.11 * np.sin(4 * bearing + phase)
        + 0.047 * np.cos(9 * bearing)
        + 0.024 * np.sin(20 * bearing - phase)
        - 0.09
    )
    far = ledge - 0.09 + 0.06 * np.sin(bearing * 7 + phase)
    rough = np.sin(153 * bearing + 60 * v) * np.sin(
        267 * v - 16 * bearing
    ) + rng.normal(0.0, 1.0, v.shape)
    stone = 80 + 90 * np.cos(15 * bearing) * np.sin(31 * v) + rough * 11
    base = np.stack(
        [113 + stone * 0.13, 153 + stone * 0.13, 188 + stone * 0.13], axis=-1
    )
    base[v < ledge] = [88, 113, 154]
    base[v < far] = [128, 153, 189]
    base[v < far - 0.045] = [216, 204, 154]
    base += np.where(v < far - 0.045, 4.0, 15.0)[:, :, None] * rough[:, :, None]
    if role == "detail":
        radius = np.hypot((x - w * 0.53) / 116, (y - h * 0.45) / 74)
        base[:] = np.where(
            (radius < 1.0)[:, :, None],
            np.array([72, 90, 122]),
            np.array([135, 162, 193]),
        )
        base += rough[:, :, None] * 16.0
        for _ in range(30):
            pos = int(rng.integers(133, 360)), int(rng.integers(68, 180))
            cv.circle(base, pos, int(rng.integers(1, 5)), (58, 76, 103), -1)
    image = np.clip(base, 9, 242).astype(np.uint8)
    if fault != "scale":
        d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        n = 72 if role == "detail" else 42
        card = (
            cv.aruco.generateImageMarker(d, RIG["marker_id"], n)
            if hasattr(cv.aruco, "generateImageMarker")
            else cv.aruco.drawMarker(d, RIG["marker_id"], n)
        )
        image[-n - 24 : -8, 8 : n + 24] = 237
        image[-n - 16 : -16, 16 : 16 + n] = card[:, :, None]
    if fault == "blur":
        image = cv.GaussianBlur(image, (29, 29), 6.0)
    if fault == "clipped":
        image[:] = 255
    return image


def visit(
    path: Path, seed: int, number: int, *, fault="none", revision=1, ambient_packet=None
):
    natural(seed, 0, 99999999)
    natural(number, 1, 9)
    if fault not in (
        "none",
        "blur",
        "scale",
        "clipped",
        "heading",
        "missing",
        "gap",
        "long",
        "clock",
        "datum",
        "unit",
        "cross",
        "unknown",
        "short",
    ):
        raise ValueError("fault")
    scoped = dict(
        run=f"virtual-{seed}",
        site=f"station-{number}",
        subject=f"tile-{number}",
        epoch=11,
    )
    captures = []
    for i, role in enumerate(ROLES):
        if (
            fault == "missing"
            and role == "east"
            or fault == "gap"
            and role == "ambient"
        ):
            continue
        ms = 1000 + number * 250000 + i * 8500
        if role == "fix" and fault == "long":
            ms += 172000
        key = dict(**scoped, capture=f"s{number}-{role}-r{revision}", ms=ms)
        bearing = AZIMUTHS.get(role)
        reference = 60.0 if fault == "heading" and role == "north" else bearing
        if role in ("fix", "ambient"):
            if role == "fix":
                values = dict(
                    latitude_deg=39.0 + 0.002 * number,
                    longitude_deg=-105.0 - 0.001 * number,
                    elevation_m=1570.0 + number,
                    datum=None if fault == "datum" else "WGS84-ellipsoid",
                    horizontal_accuracy_m=0.93,
                    vertical_accuracy_m=1.74,
                )
            else:
                values = dict(
                    sensor="bench-probe",
                    calibration="reference-A",
                    quantity="ambient_temperature",
                    value=19.0 + 0.32 * number,
                    unit="counts" if fault == "unit" else "degC",
                    uncertainty=0.25,
                    quality="missing" if fault == "unknown" else "measured",
                )
            raw = canonical(dict(**key, values=values)) + b"\n"
            if role == "ambient" and ambient_packet is not None:
                raw = ambient_packet(key)
            name = role + ".json"
            source = "virtual-fix" if role == "fix" else "bench-probe"
        else:
            raw = encode(
                landscape(
                    10 * seed + number, role, fault if role == "detail" else "none"
                )
            )
            name = role + ".png"
            source = RIG["camera"]
        seal(path / name, raw)
        entry = dict(
            **key,
            role=role,
            source=source,
            file=name,
            sha256=digest(raw),
            heading_deg=bearing,
            reference_deg=reference,
        )
        if fault == "clock" and role == "east":
            entry["epoch"] += 1
        if fault == "cross" and role == "south":
            entry["site"] = "different"
        captures.append(entry)
    camera = {**RIG, "hfov_deg": 80.0 if fault == "short" else RIG["hfov_deg"]}
    info = dict(
        schema=SCHEMA,
        **scoped,
        revision=revision,
        profile="inert-landscape",
        operator="fixture-review",
        camera=camera,
        captures=captures,
    )
    seal(path / "site.json", canonical(info) + b"\n")
    return info
