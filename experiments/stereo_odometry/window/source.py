"""Read only a named, pinned stereo route. Load GPS in a separate scoring pass."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile
import hashlib
import cv2
import numpy as np

from stereo_quality.data import Images
from .. import devon as D

DEVELOPMENT = (22, 21, 8)
RESERVED = (20, 12)


@dataclass(frozen=True)
class Route:
    number: int
    first: int
    last: int
    archive: str

    @property
    def name(self):
        return f"grey-rectified-512x384-s{self.number:02}.zip"

    def times(self, root):
        rows = D.log(root, "image-times")
        values = []
        for i in range(self.first, self.last + 1):
            index, stamp = rows[i - 1].split()
            value = D.parse_time(stamp)
            if int(index) != i or (values and values[-1] >= value):
                raise ValueError("out of order image log")
            values.append(value)
        return values

    def frames(self, root):
        path = Path(root) / self.name
        h = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(1 << 20), b""):
                h.update(data)
        if h.hexdigest() != self.archive:
            raise ValueError("changed image archive")
        t = self.times(root)
        with ZipFile(path) as z:
            if len(set(z.namelist())) != len(z.namelist()):
                raise ValueError("duplicate image record")
            for i, stamp in enumerate(t, self.first):

                def read(side):
                    k = f"grey-rectified-{side}-{i:06}.pgm"
                    if z.getinfo(k).file_size > 512 * 384 + 1024:
                        raise ValueError("oversize camera frame")
                    return D.decode(z.read(k))

                yield i, stamp, Images(D.CAMERA, read("left"), read("right"))

    def reference(self, root):
        attitude = np.loadtxt(D.log(root, "known-orientations"))
        (row,) = attitude[attitude[:, 0] == self.first]
        length = np.linalg.norm(row[1:4])
        if not np.isfinite(row).all() or abs(length - 1) > 1.0e-5:
            raise ValueError("invalid starting orientation")
        initial = cv2.Rodrigues(-row[1:4] * row[4] / length)[0]
        gps = np.loadtxt(D.log(root, "gps-topocentric"))[self.first - 1 : self.last]
        n = self.last - self.first + 1
        if (
            gps.shape != (n, 4)
            or not np.isfinite(gps).all()
            or not np.array_equal(gps[:, 0], np.arange(self.first, self.last + 1))
        ):
            raise ValueError("misaligned survey")
        return initial, gps[:, 1:] - gps[0, 1:]


def resolve(number):
    if number in DEVELOPMENT:
        return Route(number, *D.SEQUENCES[number], D.HASHES[D.name(number)])
    if number not in RESERVED:
        raise ValueError("unknown traverse")
    from .held import ARCHIVES

    return Route(number, *ARCHIVES[number])
