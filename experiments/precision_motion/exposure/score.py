"""Whole-motion calibration and paired evaluation. Never used by an estimator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from keyframe_motion import cohort
from rover_replay.records import digest
from study_io import opencv

from . import replay, scenes, optics, tracker

N_BOOT = 4000
BOOT_SEED = 713119


@dataclass(frozen=True)
class Results:
    keys: dict
    rows: tuple
    arrays: dict

    @property
    def physics(self):
        return {r["physics"] for r in self.rows}

    def group(self, name):
        return np.flatnonzero([r["group"] == name for r in self.rows])

    def errors(self):
        x = self.arrays
        return np.linalg.norm(
            x["poses"][..., :2] - x["truth"][:, None, None, :, :2], axis=-1
        )


def read(root, *parts):
    if not parts or len(parts) != len(set(parts)):
        raise ValueError("empty or repeated exposure block")
    rows, arrays, keys = [], [], {}
    for part in parts:
        collection, items = replay.store(root, part)
        keys[part] = collection.inventory()[1]
        for (row, x), item in zip(collection.read(), items, strict=True):
            i = row["index"]
            if (
                i != len(rows) % len(items)
                or row["seed"] != item.case.seed
                or row["draw"] != item.case.index
                or row["group"] != item.group
                or (item.physics and row["physics"] != item.physics)
                or set(row["views"]) != set(scenes.VIEWS)
                or len({s["digest"] for s in row["views"].values()})
                != len(scenes.VIEWS)
                or any(
                    row["views"][view]["absent"]
                    != np.flatnonzero(x["state"][j] == optics.State.ABSENT).tolist()
                    for j, view in enumerate(scenes.VIEWS)
                )
            ):
                raise ValueError("wrong physical draw or intervention")
            rows.append(dict(row, part=part))
            arrays.append(x)
    result = Results(
        keys, tuple(rows), {k: np.stack([x[k] for x in arrays]) for k in arrays[0]}
    )
    if len(result.physics) != len(rows) or len({r["motion"] for r in rows}) != len(
        rows
    ):
        raise ValueError("reused motion")
    return result


def statistic(errors, scale):
    """One worst-case score per motion across paired optics and the entire path."""
    if (
        errors.shape != scale.shape
        or errors.shape != (scenes.TAKE, len(scenes.VIEWS), scenes.STEPS)
        or not np.isfinite(errors).all()
        or not np.isfinite(scale).all()
        or errors.min() < 0
        or scale.min() <= 0
    ):
        raise ValueError("invalid exposure calibration panel")
    scores = (errors / scale).max(axis=(1, 2))
    rank = int(np.ceil(0.95 * (len(scores) + 1)))
    return dict(motions=len(scores), rank=rank, value=float(np.sort(scores)[rank - 1]))


def calibrate(data):
    if set(data.keys) != {"cal"}:
        raise ValueError("wrong exposure calibration split")
    errors = data.errors()[:, :, -1]
    scale = data.arrays["scale"][:, :, -1]
    strata = {}
    for group in scenes.GROUPS:
        i = data.group(group)
        strata[group] = statistic(errors[i], scale[i])
    multiplier = max(x["value"] for x in strata.values())
    if not 0 < multiplier <= 1e5:
        raise ValueError("unusable exposure calibration")
    return dict(
        format="exposure-scale-1",
        scope="synthetic",
        source=data.keys["cal"],
        strata=strata,
        multiplier=multiplier,
    )


def paired(differences):
    """Rows in block order. Resample motions inside each physics population."""
    b, g = len(scenes.TEST), scenes.TAKE
    if (
        differences.shape != (b * g, len(replay.METHODS) - 1)
        or not np.isfinite(differences).all()
    ):
        raise ValueError("incomplete paired panel")
    rng = np.random.default_rng(BOOT_SEED)
    ids = rng.integers(g, size=(N_BOOT, b, g)) + np.arange(b)[None, :, None] * g
    resampled = differences[ids].mean(axis=(1, 2))
    interval = np.quantile(resampled, [0.025, 0.975], axis=0)
    return {
        name: dict(
            mean_m=float(differences[:, i].mean()),
            interval95_m=interval[:, i].tolist(),
            blocks_m=differences[:, i].reshape(b, g).mean(-1).tolist(),
            improved=int((differences[:, i] < 0).sum()),
            worse=int((differences[:, i] > 0).sum()),
        )
        for i, name in enumerate(replay.METHODS[:-1])
    }


def endpoint(e):
    end = e[..., -1]
    return dict(
        mean_m=float(end.mean()),
        p95_m=float(np.quantile(end, 0.95)),
        worst_m=float(end.max()),
        over80=int((end > 0.08).sum()),
        over200=int((end > 0.20).sum()),
        path_m=float(e.mean()),
        between_m=float(e[..., ::2].mean()),
        worst_step_m=float(e.max()),
    )


def coverage(error, radius):
    if (
        error.shape != radius.shape
        or error.ndim != 3
        or not error.size
        or not np.isfinite(error).all()
        or not np.isfinite(radius).all()
        or radius.min() <= 0
        or error.min() < 0
    ):
        raise ValueError("invalid exposure coverage panel")
    narrow = radius <= 0.08
    missed = narrow & (error > 0.08)
    return dict(
        simultaneous=int((error <= radius).all(axis=(1, 2)).sum()),
        steps=int(error.size),
        mean_m=float(radius.mean()),
        narrow=int(narrow.sum()),
        narrow_miss=int(missed.sum()),
        narrow_miss_drives=int(missed.any(axis=(1, 2)).sum()),
        end_narrow=int(narrow[..., -1].sum()),
        end_narrow_miss=int(missed[..., -1].sum()),
    )


def summarize(errors, scales, states, reasons, closure, factor):
    # View axis remains intact until each paired difference has been formed.
    scores = {
        method: endpoint(errors[:, :, i]) for i, method in enumerate(replay.METHODS)
    }
    per_motion = errors[..., -1].mean(axis=1)
    delta = per_motion[:, -1:] - per_motion[:, :-1]
    return dict(
        motions=len(errors),
        views=errors.shape[1],
        scores=scores,
        candidate_minus=paired(delta),
        bounds={
            "stacked": coverage(errors[:, :, 0], scales[:, :, 0]),
            "adaptive": coverage(errors[:, :, -1], scales[:, :, -1]),
            "calibrated": coverage(errors[:, :, -1], scales[:, :, -1] * factor),
        },
        exposures={s.name.lower(): int((states == s).sum()) for s in optics.State},
        closure=dict(
            checked=int((closure >= 0).sum()),
            rejected=int((closure > tracker.MAX_CLOSURE_M).sum()),
            affected_motions=int(
                (closure > tracker.MAX_CLOSURE_M).any(axis=(1, 2)).sum()
            ),
        ),
        updates={
            method: {
                name: int((reasons[:, :, i] == k).sum())
                for k, name in enumerate(replay.REASONS)
            }
            for i, method in enumerate(replay.UNCERTAINTY)
        },
    )


def decision(groups):
    primary = groups["hard"]["damaged"]["candidate_minus"]
    passed = {
        "primary": all(
            primary[name]["interval95_m"][1] < 0
            for name in ("stacked", "keyframe", "sticky")
        ),
        "always": primary["always"]["mean_m"] <= 0.002,
    }
    for name in scenes.GROUPS:
        scores = groups[name]["clean"]["scores"]
        passed[name + "_clean"] = all(
            scores["adaptive"][unit] - scores["stacked"][unit] <= 0.002
            for unit in ("mean_m", "path_m")
        )
    passed["tail"] = (
        sum(
            g["damaged"]["scores"]["adaptive"]["over80"]
            - g["damaged"]["scores"]["stacked"]["over80"]
            for g in groups.values()
        )
        <= 0
    )
    return dict(criteria=passed, advance_in_simulation=all(passed.values()))


def report(held, factor):
    errors = held.errors()
    x = held.arrays
    views = {v: [i] for i, v in enumerate(scenes.VIEWS)}
    views["damaged"] = [scenes.VIEWS.index(v) for v in scenes.DAMAGE]
    views["all"] = list(range(len(scenes.VIEWS)))
    groups = {}
    for group in scenes.GROUPS:
        ids = held.group(group)
        if [held.rows[i]["part"] for i in ids] != [
            name for name in scenes.TEST for _ in range(scenes.TAKE)
        ]:
            raise ValueError("misordered comparison population")
        groups[group] = {}
        for name, cols in views.items():
            pick = np.ix_(ids, cols)
            groups[group][name] = summarize(
                errors[pick],
                x["scale"][pick],
                x["state"][pick],
                x["reason"][pick],
                x["closure_m"][pick],
                factor,
            )
    return dict(groups=groups, decision=decision(groups))


def run(root, *, verify=False):
    opencv.serial()
    dev, cal, held = read(root, "dev"), read(root, "cal"), read(root, *scenes.TEST)
    if (
        dev.physics & cal.physics
        or dev.physics & held.physics
        or cal.physics & held.physics
    ):
        raise ValueError("motion reused across exposure splits")
    calibration = calibrate(cal)
    key = cohort.store(root / "calibration.json", calibration, verify)
    result = dict(
        format="exposure-comparison-1",
        scope="synthetic",
        sources=dev.keys | cal.keys | held.keys,
        calibration=key,
        driver=digest(Path(__file__).read_bytes()),
        seed=BOOT_SEED,
        replicates=N_BOOT,
        **report(held, calibration["multiplier"]),
    )
    return cohort.store(root / "results.json", result, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
