"""NumPy-only recount of all fresh suspension panels and the primary decision."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .. import recount as r

PARTS = {
    "calibration": 3072,
    "test": 2048,
    "geometry": 1024,
    "lag_grip": 1024,
    "masked": 2048,
    "wrong_view": 2048,
    "blank": 2048,
}


def gates(sensor, row, current, previous):
    ok = row["support"].copy()
    if sensor == "full":
        ok &= row["risk"].astype(float) < previous["risk"]["value"]
        old = ok & (row["strip"].astype(float) < previous["strip"]["value"])
        checks = {
            k: ok & (row[k].astype(float) < current[k]["value"])
            for k in ("strip", "sweep", "poses")
        }
        flag = row["alarm"][:, None]
        return dict(
            **checks,
            legacy=old,
            sweep_alarm=checks["sweep"] & np.isin(flag, (0, 1)),
            sweep_strict=checks["sweep"] & (flag == 0),
        )
    if sensor != "blind":
        raise ValueError("unknown sensor")
    ok &= row["risk"].astype(float) < previous["estimated_risk"]["value"]
    old = (
        ok
        & (row["strip"].astype(float) < previous["estimated"]["value"])
        & (row["rigid"].astype(float) < previous["rigid"]["value"])
    )
    masks = {"legacy": old}
    for left in ("strip", "sweep"):
        for right in ("rigid", "command"):
            masks[left + "_" + right] = (
                ok
                & (row[left].astype(float) < current[left]["value"])
                & (row[right].astype(float) < current[right]["value"])
            )
    return masks


def bootstrap(after, before, metrics):
    # Compare one forward-goal indicator. Resample whole starts together.
    d = after[:, 0].astype(int) - before[:, 0].astype(int)
    rng = np.random.default_rng(739199)
    means = []
    for _ in range(100):
        means.extend(d[rng.integers(0, len(d), (40, len(d)))].mean(1))
    actual = [d.mean(), *np.percentile(means, [2.5, 97.5])]
    r.require(
        np.allclose(
            actual, [metrics[k] for k in ("delta", "lo", "hi")], rtol=0, atol=1e-13
        )
        and (d > 0).sum() == metrics["gain"]
        and (d < 0).sum() == metrics["loss"],
        "paired gains",
    )


def recount(sensor, row, new, previous, ledger, outcomes, analysis, *, primary):
    actual, hit = outcomes["actual"], outcomes["hit"]
    truth, arrival = r.pose_cost(actual)
    rank, _ = r.pose_cost(row["state"])
    masks = gates(sensor, row, new, previous)
    r.require(set(masks) == set(analysis["choices"]), "missing geometry variant")
    retained = {}
    for k, mask in masks.items():
        prefix = sensor + "." + k
        selected = r.choice(mask, rank)
        stats = r.flags(selected, hit, truth, arrival)
        r.require(
            np.array_equal(mask, ledger[prefix + ".admitted"])
            and np.array_equal(selected, ledger[prefix + ".selected"]),
            "choice mismatch " + prefix,
        )
        m = analysis["choices"][k]
        r.require(
            m["starts"] == len(hit)
            and int(mask.sum()) == m["admissions"]
            and m["leaks"] == (mask & hit).any(1).sum()
            and m["leaked_plans"] == (mask & hit).sum(),
            "geometric loss",
        )
        for name, v in stats.items():
            r.require(
                v[:, 0].sum() == m["primary"][name]
                and v[:, 1:].sum() == m["offset"][name],
                "outcome mismatch",
            )
        retained[k] = stats["useful"]
    if primary:
        for key, record in analysis["paired"].items():
            after, before = key.split("-")
            bootstrap(retained[after], retained[before], record["interval"]["useful"])
    return len(hit) * 5 * len(masks)


def verdict(summaries):
    nominal = summaries["test"]["full"]
    useful = nominal["paired"]["sweep-strip"]["interval"]["useful"]
    result = dict(
        lower_bound=useful["lo"] > 0.10,
        holds=nominal["choices"]["sweep"]["primary"]["holds"]
        <= nominal["choices"]["strip"]["primary"]["holds"],
    )
    for k in ("test", "geometry", "lag_grip"):
        choices = summaries[k]["full"]["choices"]
        result[k + "_strikes"] = (
            choices["sweep"]["primary"]["strikes"]
            <= choices["strip"]["primary"]["strikes"]
        )
    return {**result, "pass": all(result.values())}


def run(root, index=r.LOCKS / "suspension.json"):
    spec = json.loads(index.read_bytes())
    r.require(
        set(spec["summaries"]) == set(PARTS)
        and spec["version"] == "suspension-audit-1",
        "panel list",
    )
    limits = json.loads(
        r.body(root / "calibration/thresholds.json", spec["calibration"])
    )
    r.require(
        limits["pilot"] is False
        and limits["starts"] == 3072
        and limits["source"] == spec["draws"]["calibration"]
        and limits["selection"]["seed"] == 739183,
        "calibration identity",
    )
    code = sha256(r.encode(limits["selection"])).hexdigest()
    total = 0
    summaries = {}
    old = None
    for k, n in PARTS.items():
        folder = root / k
        doc = json.loads(r.body(folder / "summary.json", spec["summaries"][k]))
        part = k if k in spec["draws"] else "test"
        if old is None:
            old = doc["old"]
        r.require(
            doc["selection"] == code
            and doc["panel"] == k
            and doc["source"] == spec["draws"][part]
            and doc["pilot"] is False
            and doc["groups"] == n
            and doc["thresholds"] == spec["calibration"]
            and doc["old"] == old
            and doc["resampling"] == dict(draws=4000, seed=739199),
            "panel receipt " + k,
        )
        if k == "test":
            physical = doc["files"]["outcomes"]
        if part == "test":
            r.require(doc["files"]["outcomes"] == physical, "changed physical outcome")
        data = {
            f: r.arrays(folder / (f + ".npz"), doc["files"][f])
            for f in ("traces", "actions", "outcomes")
        }
        hit = data["outcomes"]["hit"]
        r.require(hit.shape == (n, 7) and hit.dtype == bool, "physical layout")
        summaries[k] = doc["analysis"]
        for sensor in ("full", "blind"):
            row = {
                name.split(".")[1]: v
                for name, v in data["traces"].items()
                if name.startswith(sensor + ".")
            }
            new = limits["level"][sensor]
            if k == "calibration":
                for name, value in new.items():
                    r.require(
                        r.threshold(row[name], row["support"], hit, 1) == value,
                        "geometric threshold",
                    )
            total += recount(
                sensor,
                row,
                new,
                old,
                data["actions"],
                data["outcomes"],
                summaries[k][sensor],
                primary=k == "test",
            )
    return dict(decisions=total, primary=verdict(summaries))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(run(p.parse_args().root), sort_keys=True))


if __name__ == "__main__":
    main()
