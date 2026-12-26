"""Replay calibrated choices from original sensors, compare every guarded action.

Reference decisions use trained framework outputs. The second traversal uses
the accelerated feature reader and portable CPU forecasts on individual starts.
A changed hold, an unsafe admission and a harmless numeric tie stay distinct.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import io

import numpy as np
from contact_study import screen
from rover_replay.records import canonical, digest, parse
from .. import (
    assessment as a,
    cache,
    corpus,
    evaluation,
    fit,
    forecast,
    portable,
    screening,
)
from . import audit, decision, inputs

TESTS = tuple(k for k in evaluation.PANELS if not k.endswith("bf16"))
DEV = tuple("dev_" + fault for fault in cache.FAULTS)


def names(fault):
    return (
        ("no_wheels",)
        if fault == "no_wheels"
        else ("paired", "small", "student", "sadl", "ensemble")
    )


def arrangement(name):
    if name in DEV:
        return "dev", name[4:]
    if name not in TESTS:
        raise ValueError("unsupported comparison")
    return evaluation.PANELS[name][:2]


def validate_base(folder, sig, panel, part, fault, models, calibration, source):
    raw = (folder / "summary.json").read_bytes()
    if digest(raw) != sig:
        raise ValueError("changed decision evidence")
    summary = parse(raw)
    expected = dict(
        version="action-evaluation-1",
        name=panel,
        part=part,
        fault=fault,
        video=evaluation.PANELS[panel][2],
        models=models,
        calibration=calibration,
    )
    if (
        canonical(summary) != raw
        or any(summary.get(k) != v for k, v in expected.items())
        or any(summary["source"].get(k) != v for k, v in source.items())
    ):
        raise ValueError("mismatched selection or simulation")

    def checked(file, key):
        data = (folder / file).read_bytes()
        if digest(data) != summary[key]:
            raise ValueError("changed " + key)
        return data

    rows, models = forecast.unpack(checked("outcomes.npz", "forecasts"))
    with np.load(
        io.BytesIO(checked("actions.npz", "actions")), allow_pickle=False
    ) as packed:
        actions = dict(packed)
    return rows, models, actions


def exact(ref, row):
    if (
        ref.shape != row.shape
        or ref.dtype != row.dtype
        or ref.tobytes() != row.tobytes()
    ):
        raise ValueError("trace disagrees with registered evaluation")


def mechanism(mask, table, actual, hit, trace=None, prefix=None):
    out = {}
    if trace is not None:
        exact(trace[prefix + ".admitted"], mask)
    for method, ranks in table.ranks().items():
        scores, events = a.choices(ranks, mask, actual, hit)
        if trace is not None:
            exact(trace[prefix + "." + method], events["selected"].astype("i1"))
        out[method] = (scores, events)
    return out


def difference(ref, out):
    """Report primary-goal counts separately from other dependent commands."""
    before, base = ref
    after, candidate = out
    changed = base["selected"] != candidate["selected"]
    result = dict(changed=int(changed.sum()), requests=int(changed.size))
    for key, s in (("primary", slice(0, 1)), ("offset", slice(1, None))):
        moves = {}
        for event in ("held", "strike", "terminal", "useful"):
            b = base[event][:, s]
            c = candidate[event][:, s]
            moves[event] = dict(gained=int((~b & c).sum()), lost=int((b & ~c).sum()))
        result[key] = dict(
            reference=before[key],
            replay=after[key],
            changed=int(changed[:, s].sum()),
            transitions=moves,
        )
    return result


def compare(
    gate,
    reference,
    proposal,
    ref_flags,
    support,
    strip,
    actual,
    hit,
    traces=None,
    *,
    check_single=True,
):
    n = len(actual)
    reference.check(n)
    proposal.check(n)
    name = gate.name
    level = gate.height.percent
    geo = gate.height.admitted(strip, support)
    risk = gate.strike.admitted(proposal.probability, support)
    permitted = ref_flags["guarded"]
    assert_mask = geo & risk
    tighter = assert_mask & (
        proposal.probability.astype(float) + decision.MARGIN < gate.strike.value
    )
    if traces is not None:
        for kind in ("height", "screen"):
            exact(traces[f"{name}.{kind}{level}.admitted"], ref_flags[kind])
    ref = mechanism(permitted, reference, actual, hit, traces, f"{name}.guarded{level}")
    changed = proposal.probability.astype(float) - gate.strike.value
    old = reference.probability.astype(float) - gate.strike.value
    details = dict(
        plans=int(support.size),
        supports=int(support.sum()),
        geometry_changes=int((geo != ref_flags["height"]).sum()),
        risk_changes=int((risk != ref_flags["screen"]).sum()),
        probability_ties=int(((old == 0) & support).sum()),
        risk_in_band=int(((abs(old) <= decision.MARGIN) & support).sum()),
        shifted_band=int(((abs(changed) <= decision.MARGIN) & support).sum()),
    )
    if reference.ranks().keys() != proposal.ranks().keys():
        raise ValueError("different actor")
    for tag, mask in (("strict", assert_mask), ("margin", tighter)):
        c = mechanism(mask, proposal, actual, hit)
        if check_single:
            for i in range(n):
                single = a.Forecast(
                    **{
                        k: v[i : i + 1]
                        for k, v in vars(proposal).items()
                        if v is not None
                    }
                )
                review = portable.Review(single, support[i], strip[i])
                d = gate.apply(review, margin=tag == "margin")
                exact(d.admitted, mask[i])
                for method, pick in d.selected.items():
                    exact(pick, c[method][1]["selected"][i])
        details[tag] = dict(
            admitted=int(mask.sum()),
            added=int((mask & ~permitted).sum()),
            dropped=int((permitted & ~mask).sum()),
            leaking=int((mask & hit).any(1).sum()),
            struck_added=int((mask & ~permitted & hit).sum()),
            struck_dropped=int((~mask & permitted & hit).sum()),
            choices={k: difference(ref[k], c[k]) for k in ref},
        )
    return details


def stream(root, part, fault):
    cfg, entries, _ = corpus.catalog(root / "source", part)
    if cfg["groups"] != corpus.COUNTS[part]:
        raise ValueError("partial panel")
    keys = [k for k in corpus.OBS if k != "encoder" or fault != "no_wheels"]
    for entry in entries:
        batch = cache.intervene(
            corpus.read(root / "source", part, entry, keys=keys), fault
        )
        for i in range(entry["count"]):
            yield {k: v[i] for k, v in batch.items()}


def prior(d):
    return a.Forecast(
        np.concatenate(
            (
                d["paired"][:, 4::5],
                d["slip_prior"][:, 4::5, None],
                d["tilt_prior"].reshape(7, 4, 5).max(2, keepdims=True),
            ),
            -1,
        )[None],
        d["risk"][None],
    )


def batch(predictions):
    return a.Forecast(
        **{
            k: np.concatenate([getattr(m, k) for m in predictions])
            for k, v in vars(predictions[0]).items()
            if v is not None
        }
    ).check(len(predictions))


def replay(reader, predictors, observations, original, fault):
    forecasts = {k: [] for k in names(fault)}
    altered = {}
    pair = sha256()
    support = []
    strip = []
    for i, sample in enumerate(observations):
        portable.check(sample, portable.STAMP, wheels=fault != "no_wheels")
        row = reader.inspect(**sample)
        true = {k: v[i] for k, v in original.items()}
        x, y = audit.identity(row), audit.identity(true)
        pair.update(canonical([x, y]))
        for key in x:
            if x[key] != y[key]:
                diff = altered.setdefault(key, dict(changed=0, first=i, max_abs=0.0))
                diff["changed"] += 1
                diff["max_abs"] = max(
                    float(np.max(abs(row[key].astype(float) - true[key]))),
                    diff["max_abs"],
                )
        prev = {k: net.forward(row) for k, net in predictors.items()}
        if fault != "no_wheels":
            prev["paired"] = prior(row)
            prev["ensemble"] = a.ensemble([prev[k] for k in fit.ENSEMBLE])
        for k in forecasts:
            forecasts[k].append(prev[k])
        support.append(row["support"])
        strip.append(np.clip(0.5 * row["link"], 0.0, 1.0))
    if len(support) != len(original["support"]):
        raise ValueError("missing replay starts")
    return (
        {k: batch(v) for k, v in forecasts.items()},
        np.stack(support),
        np.stack(strip),
        dict(pairs=pair.hexdigest(), different=altered),
    )


def measure(model, ref, fast, table, actual, hit, original, observed, archive, gates):
    delta = {
        k: float(abs(v.astype(float) - getattr(fast, k)).max())
        for k, v in vars(ref).items()
        if v is not None
    }
    radius = table["models"][model]["radius"]
    before, raw = a.intervals(ref, actual, radius)
    after, cpu = a.intervals(fast, actual, radius)
    result = {}
    for gate in gates:
        level = gate.height.percent
        if gate.name != model:
            raise ValueError("unmatched risk model")
        ref_flags = screening.masks(ref, *original, table, model, level)
        result[str(level)] = compare(
            gate, ref, fast, ref_flags, *observed, actual, hit, archive
        )
    return dict(
        difference=delta,
        reference_coverage=before,
        portable_coverage=after,
        radius_change_m=float(abs(raw - cpu).max()),
        levels=result,
    )


def report(
    root, folder, reference, selected, calibration, identity, video, name, archive, sha
):
    part, fault = arrangement(name)
    panel = forecast.panel(root, part, fault)
    data = panel.data
    saved, h = cache.read(root / "source", root / "observations", part, fault)
    if h != data.hashes["observations"] or len(data) != corpus.COUNTS[part]:
        raise ValueError("wrong sensor data")
    table = evaluation.thresholds(calibration, selected, identity)[
        "no_wheels" if fault == "no_wheels" else "clean"
    ]
    if table["source"]["source"] == data.hashes["source"]:
        raise ValueError("evaluation on calibration")
    models = (
        ("no_wheels",)
        if fault == "no_wheels"
        else tuple(k for k in portable.FAMILY if k != "no_wheels")
    )
    if part == "dev":
        if sha or archive or data.hashes["source"] != audit.DEV_SOURCE:
            raise ValueError("development lock")
        expected, _, _ = forecast.run_models(
            panel, folder, models, pinned=selected.identities
        )
        if fault != "no_wheels":
            expected["paired"] = panel.references()[0]
        traces = None
    else:
        if not (archive and sha):
            raise ValueError("missing training-framework evidence")
        raw, expected, traces = validate_base(
            archive, sha, name, part, fault, selected.digest, identity, data.hashes
        )
        for k, x in dict(
            **forecast.record(data), support=panel.support, link=panel.raw["link"]
        ).items():
            exact(raw[k], x)
    predictors = {k: portable.Predictor.load(folder, k) for k in models}
    reader = inputs.Reader.load(reference)
    predicted, support, strip, history = replay(
        reader, predictors, stream(root, part, fault), saved, fault
    )
    book = {}
    old = (panel.references()[1].probability, panel.support)
    for k in names(fault):
        gates = [
            decision.Gate.load(calibration, identity, video, k, level=level)
            for level in screen.LEVELS
        ]
        book[k] = measure(
            k,
            expected[k],
            predicted[k],
            table["thresholds"],
            panel.actual,
            panel.hit,
            old,
            (support, strip),
            traces,
            gates,
        )
    stable = not history["different"] and all(
        q["added"] + q["dropped"] == 0
        and not any(d["changed"] for d in q["choices"].values())
        for run in book.values()
        for level in run["levels"].values()
        for q in [level["strict"]]
    )
    return dict(
        version="guarded-portability-1",
        panel=name,
        n=len(data),
        backend=audit.provenance(),
        implementation={
            p: digest(Path(__file__).with_name(p).read_bytes())
            for p in ("reconcile.py", "decision.py")
        },
        calibration=identity,
        source=data.hashes,
        training_archive=sha,
        selection=selected.digest,
        inputs=history,
        models=book,
        identical_inputs_and_guarded_choices=stable,
        approval=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "models", "reference", "calibration", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("panel", choices=(*DEV, *TESTS))
    p.add_argument("--video", required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--sha")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    selected = evaluation.Selection.read(
        Path(__file__).resolve().parents[1] / "locks", portable.PRIMARY, args.video
    )
    results = report(
        args.root,
        args.models,
        args.reference,
        selected,
        args.calibration,
        args.expected,
        args.video,
        args.panel,
        args.archive,
        args.sha,
    )
    raw = canonical(results)
    corpus.write_once(args.out, raw, args.verify)
    print(
        args.panel,
        digest(raw),
        results["identical_inputs_and_guarded_choices"],
        flush=True,
    )


if __name__ == "__main__":
    main()
