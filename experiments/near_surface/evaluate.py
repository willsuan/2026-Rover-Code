"""Freeze thresholds on empty fixtures, then score matched supported probes."""

from __future__ import annotations
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np
from low_obstacles import evaluate as E, screen as base
from grasp_revisit.recording import save
from rover_replay.records import canonical, digest
from . import measure as M, model, data as D, screen as S


def source():
    return {
        **D.A.code(),
        **{
            k: digest(Path(p).read_bytes())
            for k, p in (
                ("comparison", __file__),
                ("loader", D.__file__),
                ("bootstrap", E.__file__),
            )
        },
    }


def calibrate(root, folder, earlier, pilot):
    keys = {k: D.A.repository(root, k, pilot).inventory()[1] for k in (*D.A.FIT, "dev")}
    nets = {
        k: model.Reader.load(folder, k, pilot=pilot, keys=keys) for k in model.VARIANTS
    }
    empty = D.load(root, ("cal",), pilot)
    x = empty.arrays
    if (
        x["coverage"].any()
        or x["conflict"].any()
        or any(v.case != "empty" for v in empty.scenes)
    ):
        raise ValueError("nonempty calibration")
    peaks = {k: [] for k in S.METHODS}
    for windows, valid in zip(x["inputs"], x["valid"], strict=True):
        votes = [S.maps(nets, t) for t in windows[valid.astype(bool)]]
        if votes:
            for key in S.METHODS:
                peaks[key].append(max(float(z[key][M.REGION].max()) for z in votes))
    thresholds = {k: base.limit(v) for k, v in peaks.items()}
    if None in thresholds.values():
        raise ValueError("insufficient calibration scenes")
    return dict(
        format="surface-cuts-1",
        scope="synthetic",
        pilot=pilot,
        inputs=keys,
        models={k: v.key for k, v in nets.items()},
        earlier=earlier.key,
        source=source(),
        reader=S.code(),
        calibration=empty.keys,
        windows=int(x["valid"].sum()),
        usable=len(peaks["range"]),
        total=len(empty.scenes),
        thresholds=thresholds,
        tail=0.05,
    )


def predict(data, screen):
    x = data.arrays
    ok = x["valid"].astype(bool)
    offsets = D.A.A.OFFSETS
    pose = M.G.Basis(0.0, 0.0, 0.0)
    probes = np.stack([M.G.mask(pose, M.G.Basis(t, 0.0, 0.0)) for t in offsets])
    veto = {k: np.zeros(x["conflict"].shape, bool) for k in S.METHODS}
    counts = {k: np.zeros(4, np.int64) for k in model.VARIANTS}
    for i, j in np.argwhere(ok):
        features = x["inputs"][i, j]
        values = S.maps(screen.nets, features)
        reference = x["coverage"][i, j] >= 8
        for k in model.VARIANTS:
            identified = values[k] > 0
            counts[k] += [
                np.count_nonzero(reference & identified),
                np.count_nonzero(identified),
                np.count_nonzero(reference),
                np.count_nonzero(reference | identified),
            ]
        for k, mask in S.detect(values, screen.thresholds).items():
            veto[k][i, j] = (mask & probes).any((1, 2))
    pixels = {}
    for k, v in counts.items():
        tp, pred, actual, union = map(int, v)
        pixels[k] = dict(
            intersection=tp,
            predicted=pred,
            actual=actual,
            union=union,
            precision=tp / pred if pred else None,
            recall=tp / actual if actual else None,
            iou=tp / union if union else None,
        )
    return pixels, veto


def partition(x, earlier, indices):
    valid = x["valid"][indices].astype(bool)
    a = x["scores"][indices]
    overlap = x["conflict"][indices].astype(bool)
    parent = valid[..., None] & (a[..., 0] > 0)
    supported = parent & (a[..., 1] != -1000.0)
    height = supported & (a[..., 1] <= earlier.height)
    return valid, parent, supported, height, overlap


def summary(dataset, earlier, veto, indices, full=False):
    valid, parent, supported, keep, hazard = partition(dataset.arrays, earlier, indices)
    conflict = keep & hazard
    clear = keep & ~hazard
    table = {}
    for k, v in veto.items():
        flag = v[indices]
        table[k] = dict(
            missed=int((~flag & conflict).sum()),
            incorrect=int((flag & clear).sum()),
            missed_scenes=int((~flag & conflict).any((1, 2)).sum()),
            incorrect_scenes=int((flag & clear).any((1, 2)).sum()),
        )
    out = dict(
        scenes=len(valid),
        windows=valid.size,
        registered=int(valid.sum()),
        parent_clear=int(parent.sum()),
        supported=int(supported.sum()),
        held_by_height=int((supported & ~keep).sum()),
        remaining=int(keep.sum()),
        overlap=int(conflict.sum()),
        clear=int(clear.sum()),
        overlap_scenes=int(conflict.any((1, 2)).sum()),
        methods=table,
    )
    if full:
        out["effects"] = {
            a + "_minus_" + b: dict(
                missed=E.contrast(~veto[b][indices], ~veto[a][indices], conflict),
                incorrect=E.contrast(veto[b][indices], veto[a][indices], clear),
            )
            for a, b in (
                ("range", "temporal"),
                ("color", "range"),
                ("color", "temporal"),
            )
        }
    return out


def group(data, earlier, screen):
    pixels, veto = predict(data, screen)

    def subset(labels):
        return {
            k: summary(data, earlier, veto, np.asarray(labels) == k)
            for k in sorted(set(labels))
        }

    values = dict(
        inputs=data.keys,
        all=summary(data, earlier, veto, slice(None), True),
        layouts=subset([r["layout"] for r in data.rows]),
        styles=subset([r.style for r in data.scenes]),
        pixels=pixels,
    )
    return values, veto


def score(root, folder, earlier, path, pilot):
    choice = calibrate(root, folder, earlier, pilot)
    screen = S.Screen.load(
        folder, path, earlier, pilot=pilot, expected=digest(canonical(choice) + b"\n")
    )
    test, small, pattern = [
        D.load(root, (k,), pilot) for k in ("test", "small", "pattern")
    ]
    D.separate(test, small)
    D.paired(small, pattern)
    table = {}
    masks = {}
    for k, d in (("test", test), ("small", small), ("pattern", pattern)):
        table[k], masks[k] = group(d, earlier, screen)
    for k in ("temporal", "range"):
        if not np.array_equal(masks["small"][k], masks["pattern"][k]):
            raise ValueError("color intervention changed range prediction")
    _, _, _, keep, overlap = partition(small.arrays, earlier, slice(None))
    a, b = masks["small"]["color"], masks["pattern"]["color"]
    return dict(
        format="surface-evaluation-1",
        scope="synthetic",
        pilot=pilot,
        source=source(),
        earlier=earlier.key,
        threshold=screen.key,
        samples=E.SAMPLES,
        offsets_m=list(D.A.A.OFFSETS),
        groups=table,
        paired_color_change=dict(
            missed=E.contrast(~a, ~b, keep & overlap),
            incorrect=E.contrast(a, b, keep & ~overlap),
        ),
        primary=table["small"]["all"]["effects"]["range_minus_temporal"]["missed"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "prior", "calibration", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    earlier = base.Rule.load(a.prior, a.calibration)
    if a.score:
        doc = score(a.root, a.weights, earlier, a.output, a.pilot)
        print(save(a.score, canonical(doc) + b"\n", a.verify), doc["primary"])
    else:
        doc = calibrate(a.root, a.weights, earlier, a.pilot)
        print(save(a.output, canonical(doc) + b"\n", a.verify), doc["thresholds"])


if __name__ == "__main__":
    main()
