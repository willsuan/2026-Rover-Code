"""Revisit the same selected streams and publish only a complete, checked extract."""

from __future__ import annotations

from dataclasses import asdict
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from perception.post_frames import gray_image
from rover_replay.records import canonical, digest, seal, parse
import rate_review as drive
import visual_review as visual
import stereo_replay as stereo

from . import scan, align
from .profile import Profile, require

MAX_EXTRACT = 1 << 30


def checked_path(bag, out):
    dest = Path(out)
    require(not dest.is_symlink(), "output cannot be a symbolic link")
    path = Path(bag).resolve(strict=True)
    dest = dest.resolve()
    require(
        path != dest and path not in dest.parents and dest not in path.parents,
        "use a separate output",
    )
    return dest


def prepare(bag, config, rates=None):
    p = Profile(parse(drive.read(config)))
    run = scan.collect(bag, p)
    raw = None if rates is None else drive.read(rates)
    selection = align.select(run, raw)
    return run, selection, raw


def report(selection):
    return dict(**selection.audit, errors=selection.errors)


def write_report(bag, out, selection, *, verify=False):
    dest = checked_path(bag, out)
    data = canonical(report(selection)) + b"\n"
    if verify:
        require(
            dest.is_file() and dest.read_bytes() == data, "alignment report differs"
        )
    else:
        if dest.exists():
            raise FileExistsError(dest)
        seal(dest, data)
    return digest(data)


def manifest(run, selection):
    p = run.p
    data = dict(
        format="rectified-stereo-v1",
        origin=p.origin,
        run=p.run,
        serial=p.serial,
        epoch=p.epoch,
        frame=p.frames["left"],
        calibration=p.calibration,
        camera=asdict(run.camera),
        observations=[],
    )
    timeline = stereo.Timeline(data)
    sources = {}
    available = selection.audit["pairing"]["candidates"]
    for slot, j in enumerate(selection.slots):
        if j is None:
            continue
        pair = available[j]
        name = f"pair-{slot:04d}"
        obs = dict(
            sample=name,
            file=name + ".npz",
            epoch=p.epoch,
            frame=p.frames["left"],
            calibration=p.calibration,
            left_ns=pair["left_ns"],
            right_ns=pair["right_ns"],
            ready_ns=pair["ready_ns"],
            clock_bound_ns=p.camera.bound_ns,
        )
        issue = timeline.check(obs)
        require(issue is None, issue)
        data["observations"].append(obs)
        for k in ("left", "right"):
            sources[k, pair[k]] = name
    require(len(sources) == 2 * len(selection.indices), "duplicate source")
    require(
        2 * run.camera.width * run.camera.height * len(selection.indices)
        <= MAX_EXTRACT,
        "split the bag into shorter acquisitions",
    )
    stereo.header(data)
    return data, sources


def gather(bag, directory, run, sources):
    """Spool one side on disk so a burst of delayed right frames cannot fill RAM."""
    copy = scan.Run(run.p)
    files = {}
    waiting = {}
    with TemporaryDirectory(dir=directory.parent) as stage:
        for key, receipt, blob, msg in scan.messages(bag, run.p):
            index = len(copy.events[key])
            copy.add(key, receipt, blob, msg)
            require(
                index < len(run.events[key])
                and copy.events[key][-1] == run.events[key][index],
                "sensor stream changed during export",
            )
            name = sources.get((key, index))
            if name is None:
                continue
            pixels = gray_image(msg)
            path = Path(stage) / (name + ".npy")
            if name not in waiting:
                np.save(path, pixels, allow_pickle=False)
                waiting[name] = key
                continue
            other = waiting.pop(name)
            require(key != other and name not in files, "repeated image")
            pair = {key: pixels, other: np.load(path, allow_pickle=False)}
            path.unlink()
            buf = io.BytesIO()
            np.savez(buf, left=pair["left"], right=pair["right"])
            data = buf.getvalue()
            stereo.decode(data, run.camera)
            (directory / (name + ".npz")).write_bytes(data)
            files[name] = digest(data)
    require(
        not waiting
        and len(files) * 2 == len(sources)
        and copy.finish().identity == run.identity,
        "sensor stream changed during export",
    )
    return files


def save(folder, bag, run, selection, rates):
    frames = folder / "frames"
    frames.mkdir()
    spec, index = manifest(run, selection)
    files = gather(bag, frames, run, index)
    camera = canonical(spec) + b"\n"
    (frames / "run.json").write_bytes(camera)
    if rates is not None:
        samples = []
        for tick, j in enumerate(selection.slots):
            name = f"pair-{tick:04d}"
            samples.append(None if j is None else dict(sample=name, sha256=files[name]))
        body = dict(**selection.body, camera_sha256=digest(camera), pairs=samples)
        (folder / "body.json").write_bytes(canonical(body) + b"\n")
        (folder / "rates.json").write_bytes(rates)
        rec = visual.open_recording(folder)
        require(
            sum(x is not None for x in rec.frames()) == len(files),
            "recording is incomplete",
        )
    output = dict(
        **report(selection),
        frames_sha256=digest(camera),
        images=files,
        body_sha256=digest((folder / "body.json").read_bytes())
        if rates is not None
        else None,
    )
    (folder / "alignment.json").write_bytes(canonical(output) + b"\n")
    return output


def equal(folder, existing):
    require(
        existing.is_dir() and not (existing / "frames").is_symlink(),
        "invalid verification folder",
    )
    for name in ("body.json", "rates.json", "alignment.json"):
        actual = existing / name
        require(
            not actual.is_symlink() and (folder / name).exists() == actual.exists(),
            "recording layout differs",
        )
    expected = {p.name for p in (folder / "frames").iterdir()}
    require(
        expected == {p.name for p in (existing / "frames").iterdir()},
        "unexpected frame set",
    )
    for path in folder.rglob("*"):
        if path.is_file():
            dest = existing / path.relative_to(folder)
            require(
                dest.is_file()
                and not dest.is_symlink()
                and dest.stat().st_size == path.stat().st_size
                and dest.read_bytes() == path.read_bytes(),
                "changed file " + path.name,
            )


def extract(bag, config, out, rates=None, *, verify=False):
    destination = checked_path(bag, out)
    if not verify and destination.exists():
        raise FileExistsError(destination)
    if verify and not destination.is_dir():
        raise FileNotFoundError(destination)
    run, selection, raw = prepare(bag, config, rates)
    require(not selection.errors, ", ".join(selection.errors))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "extract"
        folder.mkdir()
        output = save(folder, bag, run, selection, raw)
        if verify:
            equal(folder, destination)
        else:
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            folder.rename(destination)
    return output
