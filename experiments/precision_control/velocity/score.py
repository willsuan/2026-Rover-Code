"""Check the stereo correction history and score each newly generated drive."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from rover_dynamics.scores import wrapped
from rover_replay.records import digest, canonical
from study_io import opencv

from .. import audit, ledger as previous
from . import correction as V, archive, ledger
from .drive import ARMS, PARTS, S


def longitudinal(x, n):
    """Truth-only diagnostic. Score the pairs consumed by another plan."""
    if not n:
        return None, None
    path = x["poses"][: n * S.BLOCK + 1 : S.BLOCK]
    delta = np.diff(path[:, :2], axis=0)
    heading = path[:-1, 2] + 0.5 * wrapped(np.diff(path[:, 2]))
    actual = (np.cos(heading) * delta[:, 0] + np.sin(heading) * delta[:, 1]) / 0.1
    return tuple(float(np.mean(abs(x[k][:n, 0] - actual))) for k in ("prior", "motion"))


def history(arm, x, values):
    """Independently reconstruct the two midpoint rotations and support horizon."""
    calls = values["calls"]
    used = max(calls - 1, 0)
    status = x["status"].tobytes().decode("ascii")
    inhibited = "D" if values["declined"] else "H"
    if (
        status[used:] != inhibited * (V.WINDOWS - used)
        or x["edge"][used:].any()
        or x["delta"][used:].any()
        or not np.array_equal(x["prior"][2 * used :], x["motion"][2 * used :])
        or not np.array_equal(x["prior"][:, 2], x["motion"][:, 2])
    ):
        raise ValueError("late correction or altered angular speed")
    age = np.full_like(x["age"], -1)
    clocks = []
    yaw = x["estimate"][:, 2] - x["estimate"][0, 2]
    for k in range(used):
        i = 2 * (k + 1)
        segment = slice(i - 2, i)
        edge = x["edge"][k]
        prior = np.flatnonzero(x["received"][:i])
        if edge[1] != x["received"][i] or (
            edge[0] != -1 and (not len(prior) or edge[0] != prior[-1])
        ):
            raise ValueError("unmatched optical clock")
        code, delta = V.choose(arm, i, edge)
        if code != status[k] or not np.array_equal(delta, x["delta"][k]):
            raise ValueError("changed optical correction")
        difference = x["motion"][segment, :2].astype(float) - x["prior"][segment, :2]
        if code not in V.USED:
            if difference.any():
                raise ValueError("updated velocity without support")
        else:
            clocks.append(i)
        if clocks and i - clocks[-1] < 20:
            age[k + 1] = i - clocks[-1]
        # Each completed interval must explain exactly half the bounded residual.
        theta = (yaw[i - 2 : i] + yaw[i - 1 : i + 1]) / 2
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        ).transpose(2, 0, 1)
        moved = 0.1 * (rotation @ difference[:, :, None])[:, :, 0]
        if np.linalg.norm(difference, axis=1).max() > 0.300001 or not np.allclose(
            moved, 0.5 * delta, atol=5e-8, rtol=0
        ):
            raise ValueError("velocity does not reconstruct the measured displacement")
    if not np.array_equal(age, x["age"]):
        raise ValueError("changed age in the two-second response history")
    before, after = longitudinal(x, 2 * used)
    return dict(status=status, before_mps=before, after_mps=after)


def trial(config, bank, row, raw):
    if row["source"] != row["index"] + config["offset"]:
        raise ValueError("changed velocity source index")
    c, origin = audit.survey(config, bank, dict(row, index=row["source"]), raw, ARMS)
    output = {}
    for j, arm in enumerate(ARMS):
        x = {k: v[j] for k, v in raw.items()}
        corrected = arm in V.METHODS
        law = row["arms"][arm]["summary"]
        audit.confirm_sensor(
            "precision" if corrected else arm,
            x | {"motion": x["prior"]} if corrected else x,
            law["declined"],
            row["lost"],
            row["views"][arm],
        )
        record = audit.measure(c, bank.settings, row, arm, x)
        if corrected:
            record.update(history(arm, x, record))
            if (
                config["part"] == "blind"
                and row["arms"][arm] != row["arms"]["precision"]
            ):
                raise ValueError("blind correction changed the physical run")
        output[arm] = record
    law = row["arms"]["precision"]["summary"]
    survey = digest(
        canonical(
            [
                row["first"],
                law["knots_m"],
                law["clearance_m"],
                law["coverage"],
                digest(raw["intended"][0].tobytes()),
                digest(raw["up"][0].tobytes()),
            ]
        )
    )
    return output, origin, survey


def collect(root, pilot, progress=None):
    if ARMS != ledger.ARMS or PARTS != ledger.PARTS or V.STATUS != ledger.STATUS:
        raise ValueError("velocity comparison differs from registration")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    manifests, panels, controls = {}, {}, {}
    independent = set()
    t = perf_counter()
    for part in PARTS:
        store = archive.source(root, part, bank, pilot)
        manifests[part] = store.inventory()[1]
        panel = []
        for row, raw in store.read():
            z, origin, stationary = trial(store.recipe, bank, row, raw)
            idx = row["index"]
            if part in ("combined", "repeat", "ordinary"):
                if origin in independent:
                    raise ValueError("duplicated velocity evaluation draw")
                independent.add(origin)
                if part == "combined":
                    controls[idx] = (origin, stationary)
            elif origin != controls[idx][0] or (
                part != "changed" and stationary != controls[idx][1]
            ):
                raise ValueError("different survey after optical intervention")
            panel.append(z)
            if progress and (
                len(panel) % 32 == 0 or len(panel) == store.recipe["groups"]
            ):
                progress(part, len(panel), perf_counter() - t)
        panels[part] = panel
    origin = dict(
        manifests=manifests,
        protocol=store.recipe["protocol"],
        profiles=store.recipe["profiles"],
        versions=store.recipe["versions"],
        trigger=store.recipe["prior_verdict"],
        scorer={
            str(f.relative_to(Path(__file__).parent.parent)): digest(f.read_bytes())
            for f in (
                Path(__file__),
                Path(ledger.__file__),
                Path(previous.__file__),
                Path(audit.__file__),
            )
        },
        requests=sum(map(len, panels.values())),
        independent=len(independent),
        decisions=sum(
            z["calls"]
            for panel in panels.values()
            for row in panel
            for z in row.values()
        ),
    )
    return ledger.export(panels), origin


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    data, origin = collect(
        args.root, args.pilot, lambda s, n, t: print(s, n, round(t, 1), flush=True)
    )
    print(ledger.save(args.out, data, origin, args.pilot, args.verify))


if __name__ == "__main__":
    main()
