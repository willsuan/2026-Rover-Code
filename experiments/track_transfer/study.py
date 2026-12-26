"""Select on development. Score both sites once after the decision is frozen."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import recordings as rec, predict, train, assessment as report

FAULTS = ("frozen", "odometry", "delay", "shift")
KIND = "track-transfer-selection-1"
PANEL = "track-comparison-1"


def source():
    return {
        **train.signature(),
        **{
            p.name: digest(p.read_bytes())
            for p in (Path(__file__), Path(predict.__file__), Path(report.__file__))
        },
    }


def key(data):
    return digest(canonical(data))


def matched(errors, reference, challenger, route, masks):
    return report.paired(errors[reference], errors[challenger], route, masks)


def evaluate(roster, panel, kind, *, decision=None):
    if (
        kind not in ("observed", "unsupported", *FAULTS)
        or (kind == "unsupported") == panel.active
    ):
        raise ValueError("unmatched input mode")
    measured = panel.request
    q = measured.intervene(kind) if kind in FAULTS else measured
    masks = panel.masks()
    if kind in ("delay", "shift"):
        masks["altered"] = (np.abs(q.control - measured.control) > 1e-6).any(
            axis=(1, 2)
        )
    poses, spread, representations = roster.run(q, diagnose=kind == "observed")
    errors = {name: report.errors(v, panel.trajectory) for name, v in poses.items()}
    results = {
        name: report.measurements(a, panel.route, masks) for name, a in errors.items()
    }
    if decision is None:
        if panel.split != "dev" or kind != "observed":
            raise ValueError("development selection only")
        reference = report.select(results, predict.CONTROLS)
        learned = report.select(results, predict.LEARNED)
        bands = {
            k: report.development_band(errors[k][:, 0], a) for k, a in spread.items()
        }
    else:
        reference, learned = decision["chosen"]
        bands = decision["bands"]
    coverage = {
        k: report.coverage(errors[k][:, 0], a, bands[k]) for k, a in spread.items()
    }
    pairs = {
        "chosen": (reference, learned),
        "nonlinear": ("lag", "saturated"),
        "command_feedback": ("command", "saturated"),
        "physical_prior": ("direct", "physical"),
        "predictive": ("physical", "sadl"),
        "teacher": ("physical", "teacher"),
        "variance": ("physical", "variance"),
        "gyro_only": ("physical", "inertial"),
        "immediate": ("immediate", reference),
    }
    comparisons = {k: matched(errors, *v, panel.route, masks) for k, v in pairs.items()}
    # Store results locally in a compact numerical record. Coordinates are local
    # predictions, not a dump of the source sequence or an instruction stream.
    arrays = {
        **{"error_" + k: v for k, v in errors.items()},
        **{"spread_" + k: v for k, v in spread.items()},
        **{"mask_" + k: v for k, v in masks.items()},
        "route": panel.route,
        "index": panel.row,
    }
    if kind == "observed":
        arrays.update({"pose_" + k: v for k, v in poses.items()})
    entry = dict(
        site=panel.split,
        trial=kind,
        n=len(panel),
        eligible=kind == "observed",
        declines=len(panel) if kind == "unsupported" else None,
        counts=panel.counts,
        chosen=[reference, learned],
        pairs={k: list(v) for k, v in pairs.items()},
        results=results,
        comparisons=comparisons,
        bands=bands,
        coverage=coverage,
        representations=representations,
    )
    return entry, arrays


def save_run(out, name, entry, arrays, verify):
    file = train.write(out / (name + ".npz"), train.numeric(arrays), verify)
    document = canonical(dict(**entry, rows=file, columns=list(report.FIELDS)))
    return train.write(out / (name + ".json"), document, verify)


def select(root, roster, out, verify=False):
    p = rec.load(root, "dev")
    result, arrays = evaluate(roster, p, "observed")
    summary = save_run(out, "development", result, arrays, verify)
    descriptor = dict(
        format=KIND,
        source=source(),
        inputs=roster.identity,
        reference=summary,
        chosen=result["chosen"],
        bands=result["bands"],
    )
    identity = train.write(out / "selection.json", canonical(descriptor), verify)
    return identity, result["chosen"]


def validate(blob, expected, roster):
    decision = parse(blob)
    if (
        not isinstance(decision, dict)
        or digest(blob) != expected
        or canonical(decision) != blob
        or decision.get("format") != KIND
        or decision["source"] != source()
        or decision["inputs"] != roster.identity
        or len(decision["chosen"]) != 2
        or decision["chosen"][0] not in predict.CONTROLS
        or decision["chosen"][1] not in predict.LEARNED
        or set(decision["bands"]) != set(predict.LEARNED)
        or len(decision["reference"]) != 64
    ):
        raise ValueError("unrecognized transfer selection")
    for band in decision["bands"].values():
        if set(band) != {"fixed_m", "multiplier"} or not all(
            type(z) is float and np.isfinite(z) and z >= 0 for z in band.values()
        ):
            raise ValueError("invalid uncertainty")
    return decision


def sensitivity(control, altered, panels):
    masks = {k[5:]: v for k, v in altered.items() if k.startswith("mask_")}
    if not all(
        np.array_equal(control[key], altered[key]) for key in ("route", "index")
    ):
        raise ValueError("fault changes observation order")
    return {
        reader: report.paired(
            altered["error_" + reader],
            control["error_" + reader],
            control["route"],
            masks,
        )
        for reader in panels
    }


def score(root, roster, out, selection, expected, *, verify=False):
    choice = validate(selection.read_bytes(), expected, roster)
    holds = {}
    catalog = {}
    primary = {}
    for split in rec.RESERVED:
        panel = rec.load(root, split)
        leading = None
        catalog[split] = key({k: list(v) for k, v in rec.catalog(split).items()})
        for fault in ("observed", *FAULTS, "unsupported"):
            name = split + "-" + fault
            p = rec.load(root, split, active=False) if fault == "unsupported" else panel
            item, arrays = evaluate(roster, p, fault, decision=choice)
            if fault == "observed":
                primary[split] = item
                leading = arrays
            elif fault in FAULTS:
                item["increase_from_clean"] = sensitivity(
                    leading, arrays, item["results"]
                )
            holds[name] = save_run(out, name, item, arrays, verify)
            print(name, len(p), holds[name], flush=True)
    reference, learned = choice["chosen"]
    verdict = report.decision(learned, reference, primary["gravel"], primary["grass"])
    body = canonical(
        dict(
            format=PANEL,
            inputs=catalog,
            source=source(),
            selection=expected,
            chosen=choice["chosen"],
            summaries=holds,
            **verdict,
        )
    )
    return train.write(out / "comparison.json", body, verify), verdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("select", "score"))
    for field in ("data", "models", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--expected")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    train.setup(train.SEEDS[0])
    t = time.perf_counter()
    roster = predict.Roster.load(a.models)
    if a.phase == "select" and not a.selection and not a.expected:
        result = select(a.data, roster, a.out, a.verify)
    elif a.phase == "score" and a.selection and a.expected:
        result = score(a.data, roster, a.out, a.selection, a.expected, verify=a.verify)
    else:
        p.error("only scoring requires a locked selection and expected digest")
    print(*result, time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    main()
