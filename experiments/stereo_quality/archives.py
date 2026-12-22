"""Select only public training views. No web access or arbitrary archive extraction."""

from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile

MIDDLE = "https://vision.middlebury.edu/stereo/submit3/zip/"
ETH = "https://www.eth3d.net/data/"
ARCHIVES = {
    "MiddEval3-GT0-Q.zip": (
        MIDDLE,
        "489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45",
    ),
    "MiddEval3-data-Q.zip": (
        MIDDLE,
        "a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09",
    ),
    "two_view_training.7z": (
        ETH,
        "cb7683a01ba037759f30b5a4f561d302453e20f1f7095cbdc51c8564b218224b",
    ),
    "two_view_training_gt.7z": (
        ETH,
        "e440f7ec4444dfd2af33a44495f325a3aed06762432e2419277596ba7dcb9b40",
    ),
}
# Exposure and illumination variants of the same arrangement always stay together.
FIT = (
    "Adirondack",
    "ArtL",
    "Motorcycle",
    "MotorcycleE",
    "Pipes",
    "Playroom",
    "Recycle",
    "Teddy",
)
TUNE = ("Jadeplant", "Piano", "PianoL")
HOLD = ("Playtable", "PlaytableP", "Shelves", "Vintage")
TRANSFER = tuple(
    f"{family}_{i}{baseline}"
    for family, n, bases in (
        ("delivery_area", 3, "ls"),
        ("electro", 3, "ls"),
        ("facade", 1, "s"),
        ("forest", 2, "s"),
        ("playground", 3, "ls"),
        ("terrace", 2, "s"),
        ("terrains", 2, "ls"),
    )
    for i in range(1, n + 1)
    for baseline in bases
)
SPLITS = {"fit": FIT, "tune": TUNE, "held": HOLD, "transfer": TRANSFER}
FILES = ("calib.txt", "im0.png", "im1.png", "disp0GT.pfm", "mask0nocc.png")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source: Path, dest: Path):
    if dest.exists():
        raise ValueError("new output directory required")
    for name, (_, expected) in ARCHIVES.items():
        if sha(source / name) != expected:
            raise ValueError(f"unexpected archive {name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        for name in ARCHIVES:
            if name.endswith(".zip"):
                with zipfile.ZipFile(source / name) as z:
                    for scene in FIT + TUNE + HOLD:
                        for key in FILES[3:] if "GT0" in name else FILES[:3]:
                            item = f"MiddEval3/trainingQ/{scene}/{key}"
                            target = root / scene / key
                            target.parent.mkdir(exist_ok=True)
                            target.write_bytes(z.read(item))
            else:
                program = shutil.which("bsdtar")
                if not program:
                    raise RuntimeError("bsdtar with 7z support required")
                allowed = FILES[3:] if "_gt." in name else FILES[:3]
                names = [f"{scene}/{k}" for scene in TRANSFER for k in allowed]
                subprocess.run(
                    [
                        program,
                        "-xf",
                        str((source / name).resolve()),
                        "-C",
                        str(root),
                        "--",
                        *names,
                    ],
                    check=True,
                )
        hashes = {
            f"{n}/{file}": sha(root / n / file)
            for part in SPLITS.values()
            for n in part
            for file in FILES
        }
        data = dict(
            archives=[
                dict(url=prefix + name, sha256=expected)
                for name, (prefix, expected) in ARCHIVES.items()
            ],
            splits=SPLITS,
            files=hashes,
        )
        (root / "manifest.json").write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n"
        )
        root.rename(dest)
        print(
            len(hashes),
            "files in",
            sum(len(part) for part in SPLITS.values()),
            "stereo pairs",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.source, args.dest)
