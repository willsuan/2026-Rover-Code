"""Make a small, deterministic source bundle for the simulation jobs.

Run locally, inspect the file list and transfer by your institution's permitted
method. No login information, global configuration or external weights belong
in the source archive. Optional reference models must be your synthetic fits.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
DEPENDENCIES = {
    "ros2_ws/src/perception/perception": "post_observation",
    "ros2_ws/src/rover_replay/rover_replay": "camera clock drive geometry ground guard identification records wire",
    "experiments/rover_dynamics": "articulation episodes features motion observations predict response run scene scores snapshot",
    "experiments/terrain_forecast": "corpus dataset decisions fork linear native observer predict preview sensor tracks",
    "experiments/hazard_map": "features predict world",
    "experiments/single_survey": "model project",
    "experiments/contact_study": "evidence metrics predict replay scenarios screen",
}
NATIVE = {
    "contact_sampling": "binding.cpp sampling.hpp test_sampling.cpp CMakeLists.txt",
    "stereo_preview": "binding.cpp sampling.hpp projection.hpp test_projection.cpp CMakeLists.txt",
}
FITS = {
    "dynmodels/adaptive": "model.json population.npz weights.npz",
    "vmodels/paired": "model.json weights.npz",
    "contacts-models/paired": "model.json weights.npz",
}


def items(reference=None):
    for prefix, modules in DEPENDENCIES.items():
        for name in ["__init__", *modules.split()]:
            path = ROOT / prefix / (name + ".py")
            yield path.relative_to(ROOT).as_posix(), path
    name = "experiments/rover_dynamics/placeholder.json"
    yield name, ROOT / name
    for prefix, files in NATIVE.items():
        for name in files.split():
            path = ROOT / "tools" / prefix / name
            yield path.relative_to(ROOT).as_posix(), path
    folder = ROOT / "experiments/action_latents"
    for pattern in (
        "*.py",
        "cluster/*.sh",
        "cluster/*.slurm",
        "cluster/*.txt",
        "imagine/*.py",
        "augmentation/*.py",
        "association/*.py",
        "alignment/*.py",
        "impact/*.py",
        "missing_rates/*.py",
        "identification/*.py",
        "identification/profiles.json",
        "identification/CMakeLists.txt",
        "identification/*.cpp",
        "impact/rays/model.json",
        "impact/rays/weights.npz",
        "envelope/*.py",
        "efficient/*.py",
        "efficient/CMakeLists.txt",
        "efficient/*.cpp",
        "locks/*.json",
    ):
        for path in sorted(folder.glob(pattern)):
            if not path.name.startswith("test_") and path.name != "example.py":
                yield path.relative_to(ROOT).as_posix(), path
    if reference:
        for prefix, files in FITS.items():
            for name in files.split():
                yield f"reference/{prefix}/{name}", reference / prefix / name


def pack(destination, reference=None):
    stream = io.BytesIO()
    lines = []
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, path in sorted(items(reference)):
            if not path.is_file() or path.is_symlink() or path.stat().st_size > 2**20:
                raise ValueError("expected a small regular file " + name)
            blob = path.read_bytes()
            lines.append(hashlib.sha256(blob).hexdigest() + "  " + name + "\n")
            info = tarfile.TarInfo(name)
            info.mode, info.size = 0o600, len(blob)
            archive.addfile(info, io.BytesIO(blob))
        manifest = "".join(lines).encode()
        info = tarfile.TarInfo("SHA256SUMS")
        info.mode, info.size = 0o600, len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    data = gzip.compress(stream.getvalue(), mtime=0)
    with destination.open("xb") as out:
        out.write(data)
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--reference", type=Path, default=ROOT / "experiments/action_latents/reference"
    )
    args = p.parse_args()
    print(pack(args.destination, args.reference), args.destination.name)
