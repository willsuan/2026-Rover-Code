"""Verify a generated synthetic scene and assemble one offline inspection page."""

from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
from dataclasses import asdict
import math
from pathlib import Path
import re

import cv2
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import generate
from .. import reader


HERE = Path(__file__).parent
JPEG = re.compile(r"data:image/jpeg;base64,[A-Za-z0-9+/]+={0,2}")
SHA = re.compile(r"[0-9a-f]{64}")


def mark_ok(mark):
    if (
        not isinstance(mark, list)
        or len(mark) != 4
        or any(type(x) is not int for x in mark)
    ):
        return False
    x, y, measured, reference = mark
    return 0 < measured <= x < 512000 and 0 <= y < 384000 and reference >= 0


def measurement_ok(item):
    error = item["error_mm"]
    values = item["matches"]
    if (
        type(item["tracks"]) is not int
        or not 0 <= len(values) <= item["tracks"]
        or not all(map(mark_ok, values))
    ):
        return False
    if item["accepted"] is False:
        return error is None and not values
    return (
        item["accepted"] is True
        and type(error) in (int, float)
        and math.isfinite(error)
        and error >= 0
        and len(values) >= 8
    )


def verify(doc):
    if (
        doc["format"] != generate.FORMAT
        or doc["scope"] != "synthetic"
        or doc["camera"] != asdict(generate.CAMERA)
        or doc["seed"] != generate.SEED
        or doc["start"] != generate.START
        or doc["step_us"] != generate.STEP_US
        or doc["count"] != generate.COUNT
        or set(doc["groups"]) != set(generate.VIEWS)
        or doc["source"] != generate.implementation()
    ):
        raise ValueError("not the original stereo simulation")
    n = len(doc["pictures"])
    hashes = doc["pixel_hashes"]
    if (
        n != len(hashes)
        or n != len(set(hashes))
        or n < 1
        or not all(map(SHA.fullmatch, hashes))
    ):
        raise ValueError("incomplete image inventory")

    def valid(pair):
        return (
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(i) is int and 0 <= i < n for i in pair)
        )

    for view, panel in doc["groups"].items():
        if (
            set(panel["methods"]) != set(reader.METHODS)
            or len(panel["received"]) != doc["count"]
            or len(panel["lenses"]) != doc["count"]
            or panel["focus"] != generate.focus(view, panel["lenses"])
        ):
            raise ValueError("incomplete condition")
        for mode, track in panel["methods"].items():
            samples = track["samples"]
            if len(samples) != doc["count"] or not SHA.fullmatch(track["digest"]):
                raise ValueError("incomplete comparison")
            for i, (pair, item) in enumerate(
                zip(panel["received"], samples, strict=True)
            ):
                lost = view == "outages" and i in generate.MISSING
                white = view == "outages" and i in generate.BLANK
                state = item["state"]
                if (
                    (pair is not None if lost else not valid(pair))
                    or (
                        item["images"] is not None
                        if lost or white
                        else not valid(item["images"])
                    )
                    or (state == "absent") != lost
                    or (state == "unusable") != white
                    or state not in (*reader.AVAILABLE[mode], "absent", "unusable")
                    or (state == "original" and item["images"] != pair)
                    or not measurement_ok(item)
                    or (
                        item["accepted"]
                        and (
                            i == 0
                            or lost
                            or white
                            or panel["methods"]["raw"]["samples"][i - 1]["images"]
                            is None
                        )
                    )
                ):
                    raise ValueError("inconsistent measured sample")
            if any(track[k] != v for k, v in generate.totals(samples).items()):
                raise ValueError("inconsistent measured totals")


def portable(uri):
    """Reduce only display storage. Do not rescale or remeasure any image."""
    raw = b64decode(uri.split(",", 1)[1], validate=True)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != generate.CAMERA.shape:
        raise ValueError("wrong display dimensions")
    ok, data = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 43])
    if not ok:
        raise ValueError("WebP display codec unavailable")
    return "data:image/webp;base64," + b64encode(data.tobytes()).decode("ascii")


def atlas(pictures, *, compact=False):
    """Keep encoded data outside the JSON decoder. Load only visible eyes."""
    for i, uri in enumerate(pictures):
        if not isinstance(uri, str) or len(uri) > 1 << 20 or not JPEG.fullmatch(uri):
            raise ValueError("invalid display image")
        if compact:
            uri = portable(uri)
        yield f'<script id="still-{i}" type="text/plain">{uri}</script>'.encode("ascii")


def render(data, key, *, compact=False):
    template = (HERE / "viewer.html").read_bytes()
    metadata = {k: v for k, v in data.items() if k not in ("pictures", "pixel_hashes")}
    metadata["payload"] = key
    metadata["display"] = "WebP" if compact else "JPEG"
    substitutions = {
        b"/* STYLE */": (HERE / "viewer.css").read_bytes(),
        b"/* SCRIPT */": (HERE / "viewer.js").read_bytes(),
        b"__METADATA__": canonical(metadata).replace(b"<", b"\\u003c"),
        b"__ATLAS__": b"\n".join(atlas(data["pictures"], compact=compact)),
    }
    for placeholder, value in substitutions.items():
        if template.count(placeholder) != 1:
            raise ValueError("incomplete review template")
        template = template.replace(placeholder, value)
    return template


def run(folder, out, *, verify_only=False, compact=False):
    if compact:
        generate.timing.preflight()
    blob = (folder / "scene.json").read_bytes()
    key = digest(blob)
    data = parse(blob)
    del blob
    verify(data)
    if (
        canonical(generate.manifest(data, key))
        != (folder / "manifest.json").read_bytes()
    ):
        raise ValueError("changed synthetic camera evidence")
    return generate.save(out, render(data, key, compact=compact), verify_only)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true", dest="verify_only")
    p.add_argument(
        "--compact",
        action="store_true",
        help="Transcode display copies to WebP at the original resolution",
    )
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
