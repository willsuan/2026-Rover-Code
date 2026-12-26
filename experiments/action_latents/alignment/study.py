"""Freeze model and software identities before calibrating on separate scenes."""

from __future__ import annotations
from pathlib import Path
import argparse
from time import perf_counter

from rover_replay.records import canonical, digest, parse
from . import archive, assess, panel
from .. import corpus

LOCKS = Path(__file__).resolve().parents[1] / "locks"
PARTS = ("dev", "calibration", "test", "geometry", "lag_grip")
PRIOR = {
    "suspension": "ca2de79fff0f1547332df97bb4a674c722315882fc41138608d1bab7e0500610",
    "evaluation": "f7b554915f66af2a878f1f6bf638bcc0eb4f4d186ae9dbab852a02643ebb72ea",
}


def record(file, signature):
    raw = file.read_bytes()
    doc = parse(raw)
    if digest(raw) != signature or canonical(doc) != raw:
        raise ValueError("record mismatch")
    return doc


def selection(signature, development):
    names = ("study.py", "panel.py", "assess.py", "../association/detector.py")
    return dict(
        version="agreement-selection-1",
        model=signature,
        development=development,
        primary=panel.SELECTED,
        prior=PRIOR,
        files={k: digest((Path(__file__).parent / k).read_bytes()) for k in names},
    )


def release(signature, lock):
    for k, h in PRIOR.items():
        record(LOCKS / (k + ".json"), h)
    doc = record(LOCKS / "alignment.json", lock)
    if doc != selection(signature, doc["development"]):
        raise ValueError("unregistered camera reader")


def thresholds(folder, cut, lock):
    doc = record(folder / "calibration/thresholds.json", cut)
    if doc["version"] != "agreement-cutoffs-1" or doc["lock"] != lock:
        raise ValueError("unknown calibration")
    return assess.cutoffs(doc["levels"], corpus.COUNTS["calibration"])


def save(dst, body, columns, verify):
    blob = corpus.encode(columns)
    corpus.write_once(dst / "scores.npz", blob, verify)
    content = canonical(body | {"scores": digest(blob)})
    corpus.write_once(dst / "summary.json", content, verify)
    return digest(content)


def run(
    root, model, signature, out, part, *, lock=None, cut=None, pilot=False, verify=False
):
    if (
        part not in PARTS
        or (part == "dev") != (lock is None)
        or (part in PARTS[2:]) != (cut is not None)
        or pilot
        and part != "dev"
    ):
        raise ValueError("unregistered stage")
    models, training = archive.load(model, signature, pilot=pilot)
    if lock is not None:
        release(signature, lock)
    levels = None if cut is None else thresholds(out, cut, lock)
    start = perf_counter()
    data = panel.gather(root, part, models, pilot=pilot)
    elapsed = perf_counter() - start
    if data.identity == training["source"]:
        raise ValueError("fit reuse")
    dst = out / part
    results = {}
    columns = {
        f"{k}.{name}": v for k, rows in data.views.items() for name, v in rows.items()
    }
    columns["moving"] = data.moving
    if levels is None:
        levels = assess.calibrate(data)
    if part == "calibration":
        doc = canonical(
            dict(
                version="agreement-cutoffs-1",
                lock=lock,
                source=data.identity,
                levels=levels,
            )
        )
        cut = digest(doc)
        corpus.write_once(dst / "thresholds.json", doc, verify)
        print("thresholds", cut, flush=True)
    else:
        results, flags = assess.analyze(data, levels)
        columns.update({"flag." + k: v for k, v in flags.items()})
        if part == "dev":
            results["development_levels"] = levels
    body = dict(
        version="agreement-review-1",
        pilot=pilot,
        part=part,
        model=signature,
        lock=lock,
        cut=cut,
        source=data.identity,
        analysis=results,
        moving=int(data.moving.sum()),
        count=len(data.moving),
    )
    result = save(dst, body, columns, verify)
    if part == "dev" and not pilot:
        doc = canonical(selection(signature, result))
        corpus.write_once(dst / "alignment.json", doc, verify)
        print("lock", digest(doc), flush=True)
    print("summary", part, result, flush=True)
    return {"collect": elapsed, "total": perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("part", choices=PARTS)
    p.add_argument("--signature", required=True)
    p.add_argument("--lock")
    p.add_argument("--cut")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--timing", type=Path)
    a = p.parse_args()
    stats = run(
        a.root,
        a.model,
        a.signature,
        a.out,
        a.part,
        lock=a.lock,
        cut=a.cut,
        pilot=a.pilot,
        verify=a.verify,
    )
    if a.timing:
        if a.verify:
            p.error("time the first pass")
        corpus.write_once(a.timing, canonical(stats), False)


if __name__ == "__main__":
    main()
