"""Apply the check as a veto to the exact recorded 1% navigation choices."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, parse
from .. import assessment, corpus, evaluation, screening
from ..efficient import reconcile
from . import study

PLANNERS = ("sadl", "ensemble", "student", "paired", "hybrid", "frozen")


def joined(folder, expected, association, cutoffs):
    doc = (folder / "summary.json").read_bytes()
    info = parse(doc)
    if (
        canonical(info) != doc
        or digest(doc) != expected
        or info["version"] != "association-evaluation-1"
        or info["selection"] != association
        or info["thresholds"] != cutoffs
        or info["part"] != "test"
        or info["n"] != corpus.COUNTS["test"]
    ):
        raise ValueError("unregistered camera scores")
    raw = (folder / "scores.npz").read_bytes()
    if digest(raw) != info["scores"]:
        raise ValueError("changed camera evidence")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        arrays = dict(data)
    n = info["n"]
    chosen = {}
    for panel, key in (("test", "clean"), ("wrong_view", "wrong_view")):
        tag = key + ".full."
        block = np.arange(n).reshape(-1, corpus.SHARD)
        ids = block if key == "clean" else np.roll(block, 1, axis=1)
        record = info["analysis"][key]["full"]
        if not np.array_equal(ids.ravel(), arrays[tag + "source"]):
            raise ValueError("different camera assignment")
        alarms = arrays[tag + record["method"] + ".alarm"]
        if not np.array_equal(alarms, arrays[tag + "veto"]) or not np.array_equal(
            alarms | ~arrays[tag + "active"], arrays[tag + "strict"]
        ):
            raise ValueError("changed veto routing")
        chosen[panel] = {k: arrays[tag + k] for k in ("veto", "strict")}
    return info["source"], chosen


def apply_veto(ranks, admitted, recorded, actual, hit, gates):
    n = len(actual)
    if (
        set(gates) != {"veto", "strict"}
        or any(m.shape != (n,) or m.dtype != np.bool_ for m in gates.values())
        or (gates["veto"] & ~gates["strict"]).any()
    ):
        raise ValueError("inconsistent vetoes")
    before, base = assessment.choices(ranks, admitted, actual, hit)
    reconcile.exact(recorded, base["selected"].astype("i1"))
    result = dict(before=before)
    for name, hold in gates.items():
        allowed = admitted & ~hold[:, None]
        after, events = assessment.choices(ranks, allowed, actual, hit)
        if not np.array_equal(
            events["selected"], np.where(hold[:, None], -1, recorded)
        ):
            raise ValueError("changed a retained choice")
        changes = {}
        for key in ("held", "strike", "useful", "terminal"):
            delta = events[key][:, 0].astype(int) - base[key][:, 0]
            changes[key] = study.ranges(delta)
        changes["leak"] = study.ranges(events["leak"].astype(int) - base["leak"])
        result[name] = dict(after=after, delta=changes)
    return result


def compare(rows, models, actions, thresholds, gates):
    out = {}
    geometry = np.clip(0.5 * rows["link"], 0, 1)
    for name in PLANNERS:
        pred = models[name]
        mask = screening.masks(pred, geometry, rows["support"], thresholds, name, 1)[
            "guarded"
        ]
        reconcile.exact(actions[name + ".guarded1.admitted"], mask)
        out[name] = apply_veto(
            pred.ranks()["endpoint"],
            mask,
            actions[name + ".guarded1.endpoint"],
            rows["physical"],
            rows["contact"],
            gates,
        )
    return out


def outcome(scores, name):
    clean = scores["test"][name]
    wrong = scores["wrong_view"][name]
    correct = clean["veto"]["delta"]
    before = wrong["before"]["primary"]["strikes"]
    after = wrong["veto"]["after"]["primary"]["strikes"]
    passed = (
        before > 0
        and 4 * after <= before
        and correct["strike"]["total"] <= 0
        and correct["useful"]["rate"] >= -0.02
    )
    return dict(
        prevented=before - after,
        total=before,
        fraction=(before - after) / before if before else None,
        useful_loss=-correct["useful"]["rate"],
        passed=passed,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("navigation", "model", "alignment", "out"):
        p.add_argument(key, type=Path)
    for name in (
        "primary",
        "video",
        "association",
        "cutoffs",
        "calibration",
        "test",
        "wrong",
        "checks",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    selected = evaluation.Selection.read(study.LOCKS, args.primary, args.video)
    nav = evaluation.thresholds(
        args.navigation / "calibration" / "thresholds.json", selected, args.calibration
    )["clean"]
    combined, _, info = study.selection(
        args.model, args.primary, args.video, args.association
    )
    study.read(
        args.alignment / "calibration" / "thresholds.json", args.cutoffs, combined, info
    )
    source, gates = joined(args.alignment / "test", args.checks, combined, args.cutoffs)
    if source == nav["source"]["source"]:
        raise ValueError("calibration reused")
    summary = {}
    anchor = None
    identities = dict(test=args.test, wrong_view=args.wrong)
    for panel, identity in identities.items():
        part, fault, _ = evaluation.PANELS[panel]
        rows, models, actions = reconcile.validate_base(
            args.navigation / panel,
            identity,
            panel,
            part,
            fault,
            selected.digest,
            args.calibration,
            dict(source=source),
        )
        if anchor is not None:
            for key in ("physical", "contact", "stamp"):
                reconcile.exact(rows[key], anchor[key])
        anchor = rows
        summary[panel] = compare(rows, models, actions, nav["thresholds"], gates[panel])
    blob = canonical(
        dict(
            version="association-consequences-1",
            source=source,
            navigation=identities,
            checks=args.checks,
            calibration=args.calibration,
            cutoffs=args.cutoffs,
            analysis=summary,
            primary=outcome(summary, "sadl"),
        )
    )
    corpus.write_once(args.out, blob, args.verify)
    print(digest(blob), outcome(summary, "sadl"), flush=True)


if __name__ == "__main__":
    main()
