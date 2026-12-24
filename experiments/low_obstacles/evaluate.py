"""Freeze development choice, calibrate against empty fixtures and inspect probes."""

from __future__ import annotations
from dataclasses import dataclass
import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest, parse
from grasp_revisit.recording import save
from . import data as D, geometry as G, model as M, screen as S

SAMPLES = 4000


@dataclass(frozen=True)
class Probes:
    supported: np.ndarray
    estimates: dict
    pixels: dict


def predict(d, net):
    x = d.arrays
    valid = x["valid"].astype(bool)
    h = x["scores"][..., 1]
    if not valid.any():
        raise ValueError("no calibrated probe data")
    ok = valid[..., None] & (h != -1000)
    forecasts = net(x["inputs"][valid])
    if not np.isfinite(forecasts).all():
        raise ValueError("non-finite occupancy")
    truth = x["coverage"][valid] >= 8
    pixels = dict(
        count=truth.size,
        reference=int(truth.sum()),
        identified=int((forecasts > 0).sum()),
        intersection=int((truth & (forecasts > 0)).sum()),
        union=int((truth | (forecasts > 0)).sum()),
    )
    grid = G.Basis(0.0, 0.0, 0.0)
    peaks = np.zeros_like(h)
    peaks[valid] = np.stack(
        [forecasts[:, G.mask(grid, G.Basis(q, 0.0, 0.0))].max(1) for q in D.A.OFFSETS],
        axis=-1,
    )
    return Probes(ok, dict(height=h, cnn=peaks), pixels)


def cuts(probes):
    ok = probes.supported
    usable = ok.any(axis=(1, 2))
    values = {}
    for k, x in probes.estimates.items():
        peaks = np.where(ok, x, -np.inf).max(axis=(1, 2))[usable]
        values[k] = S.limit(peaks)
    return int(usable.sum()), values


def models(root, folder, pilot):
    inputs = {
        k: D.A.repository(root, k, pilot).inventory()[1] for k in (*D.A.FIT, "dev")
    }
    scores = {}
    nets = {}
    for mode in M.MODES:
        net = M.Model.load(folder, mode, pilot=pilot, keys=inputs)
        summary = parse((folder / mode / "model.json").read_bytes())
        if summary["device"] != "cpu" and pilot:
            raise ValueError("pilot comparison uses CPU")
        scores[mode] = dict(digest=net.key, best=summary["best"])
        nets[mode] = net
    chosen = min(M.MODES, key=lambda k: scores[k]["best"]["loss"])
    return inputs, scores, nets[chosen]


def identity():
    return dict(**D.code(), evaluation=digest(Path(__file__).read_bytes()))


def calibrate(root, folder, *, pilot):
    inputs, candidates, net = models(root, folder, pilot)
    d = D.load(root, ("cal",), pilot=pilot)
    if (
        d.arrays["conflict"].any()
        or d.arrays["coverage"].any()
        or any(f.case != "empty" for f in d.scenes)
    ):
        raise ValueError("only clear calibration images")
    scores = predict(d, net)
    n, threshold = cuts(scores)
    if not pilot and None in threshold.values():
        raise ValueError("insufficient independent scenes")
    return dict(
        format="low-threshold-1",
        scope="synthetic",
        pilot=pilot,
        reader=S.parameters(),
        source=identity(),
        inputs=inputs,
        models=candidates,
        selected=net.mode,
        calibration=d.keys,
        total=len(d.scenes),
        complete_windows=int(d.arrays["valid"].sum()),
        usable=n,
        tail=0.05,
        threshold=threshold,
    )


def decisions(probes, rule):
    if any(getattr(rule, k) is None for k in S.METHODS[:2]):
        # An absent threshold cannot be counted as protection.
        return {}
    veto = {k: v > getattr(rule, k) for k, v in probes.estimates.items()}
    veto["combined"] = veto["height"] | veto["cnn"]
    return veto


def contrast(reference, method, total):
    """Ratio change with matched scene resampling, including zero-probe scenes."""
    y = (method.astype(int) - reference.astype(int)) * total
    changes = y.sum((1, 2))
    bases = total.sum((1, 2))
    if not bases.sum():
        return None
    rng = np.random.default_rng(87615)
    samples = []
    for _ in range(SAMPLES // 100):
        ids = rng.integers(len(changes), size=(100, len(changes)))
        n = bases[ids].sum(1)
        samples.extend((changes[ids].sum(1)[n > 0] / n[n > 0]).tolist())
    return dict(
        total=int(bases.sum()),
        clusters=int((bases > 0).sum()),
        rate_difference=float(changes.sum() / bases.sum()),
        valid_draws=len(samples),
        interval95=np.quantile(samples, [0.025, 0.975]).tolist() if samples else None,
    )


def summarize(d, scores, veto, keep, *, full=False):
    x = d.arrays
    available = x["valid"][keep].astype(bool)
    ok = scores.supported[keep]
    original = x["scores"][keep, ..., 0].astype(bool)
    hazard = x["conflict"][keep].astype(bool)
    both = original & ok
    clear = both & ~hazard
    conflict = both & hazard
    report = {}
    for k, v in veto.items():
        flag = v[keep]
        report[k] = dict(
            missed=int((conflict & ~flag).sum()),
            detected=int((conflict & flag).sum()),
            false_veto=int((clear & flag).sum()),
            kept=int((clear & ~flag).sum()),
            any_missed=int((conflict & ~flag).any((1, 2)).sum()),
            any_false_veto=int((clear & flag).any((1, 2)).sum()),
        )
    out = dict(
        scenes=len(available),
        windows=available.size,
        registered=int(available.sum()),
        probes=ok.size,
        unsupported=int((~ok).sum()),
        parent_clear=int(original.sum()),
        unsupported_parent_clear=int((original & ~ok).sum()),
        overlaps_if_registered=int((available[..., None] & hazard).sum()),
        parent_missed=int((original & hazard).sum()),
        matched_missed=int(conflict.sum()),
        matched_clear=int(clear.sum()),
        methods=report,
    )
    if full and veto:
        height, cnn = veto["height"][keep], veto["cnn"][keep]
        out["cnn_minus_height"] = dict(
            missed=contrast(~height, ~cnn, conflict),
            false_veto=contrast(height, cnn, clear),
        )
    return out


def evaluate(root, folder, threshold, *, pilot):
    # Re-establish the entire choice without reading the held-out inputs.
    expected = digest(canonical(calibrate(root, folder, pilot=pilot)) + b"\n")
    rule = S.Rule.load(folder, threshold, pilot=pilot, expected=expected)
    d = D.load(root, ("test",), pilot=pilot)
    if any(f.seed == 49560006 for f in d.scenes):
        raise ValueError("pilot fixture reuse")
    probes = predict(d, rule.model)
    veto = decisions(probes, rule)

    def group(k):
        ids = np.array([getattr(f, k) for f in d.scenes])
        return {
            v: summarize(d, probes, veto, ids == v) for v in sorted(set(ids.tolist()))
        }

    return dict(
        format="low-test-1",
        scope="synthetic",
        pilot=pilot,
        source=identity(),
        threshold=rule.key,
        inputs=d.keys,
        samples=SAMPLES,
        calibrated=bool(veto),
        offset_m=list(D.A.OFFSETS),
        pixels=probes.pixels,
        all=summarize(d, probes, veto, slice(None), full=True),
        cases=group("case"),
        styles=group("style"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "threshold"):
        p.add_argument(name, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.score:
        doc = evaluate(a.root, a.folder, a.threshold, pilot=a.pilot)
        print(save(a.score, canonical(doc) + b"\n", a.verify), doc["all"])
    else:
        doc = calibrate(a.root, a.folder, pilot=a.pilot)
        print(
            save(a.threshold, canonical(doc) + b"\n", a.verify),
            doc["selected"],
            doc["threshold"],
        )


if __name__ == "__main__":
    main()
