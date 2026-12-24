"""Read the University of Toronto 512 x 384 rectified Devon Island release.

No network requests or executable dataset content. Archive readers stay closed
to all but the selected subsequences and named records.
"""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from stereo_quality.data import Images, Stereo


SITE = "https://asrl.utias.utoronto.ca/datasets/devon-island-rover-navigation/rover-traverse.html"
CAMERA = Stereo(
    512, 384, 387.599884033, 253.755615234, 185.114852905, 0.0, 0.239977002, 128
)
SEQUENCES = {22: (48978, 49410), 21: (48124, 48977), 8: (19790, 21508)}
HASHES = {
    "grey-rectified-512x384-s08.zip": "ea80b802a56ab89b42e6e966b079bca073606d7756faf9b1a166df5fbf6bf2d9",
    "grey-rectified-512x384-s21.zip": "8ac10b827adff006010cc671614457311e5d7cd3851c636efe81f0d117b687b0",
    "rover-traverse-logs.zip": "4f8ce0ed8c8b2b7cee3e792c207b79960a762fd4014b2b1158ea97d3b7dbd3b4",
    "grey-rectified-512x384-s22.zip": "019dadb02e4c0d36b4e303837e241779138e84229a57336b44da4d492a6f3167",
}


def name(number):
    if number not in SEQUENCES:
        raise ValueError("unknown_subsequence")
    return f"grey-rectified-512x384-s{number:02}.zip"


def checked(source, filename):
    path = Path(source) / filename
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != HASHES[filename]:
        raise ValueError("archive_digest")
    return path


def log(source, entry):
    path = checked(source, "rover-traverse-logs.zip")
    with ZipFile(path) as z:
        return (
            z.read("rover-traverse-logs/" + entry + ".txt").decode("ascii").splitlines()
        )


def parse_time(txt):
    dt = datetime.fromisoformat(txt)
    if dt.tzinfo is None:
        raise ValueError("timestamp_zone")
    delta = dt.astimezone(timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def times(source, number):
    first, last = SEQUENCES[number]
    lines = log(source, "image-times")
    stamps = []
    for i in range(first, last + 1):
        index, time = lines[i - 1].split()
        t = parse_time(time)
        if int(index) != i or (stamps and stamps[-1] >= t):
            raise ValueError("unordered_capture")
        stamps.append(t)
    return stamps


def decode(raw):
    if not raw.startswith(b"P5") or len(raw) > CAMERA.height * CAMERA.width + 1024:
        raise ValueError("image_type")
    a = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_UNCHANGED)
    if a is None or a.shape != CAMERA.shape or a.dtype != np.uint8:
        raise ValueError("image_decode")
    return a


def frames(source, number):
    """Feed only the two images and their shared logged capture times."""
    path = checked(source, name(number))
    stamps = times(source, number)
    first, last = SEQUENCES[number]
    with ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("duplicate_image")
        for i, t in enumerate(stamps, first):
            values = [
                decode(z.read(f"grey-rectified-{side}-{i:06}.pgm"))
                for side in ("left", "right")
            ]
            yield i, t, Images(CAMERA, *values)
