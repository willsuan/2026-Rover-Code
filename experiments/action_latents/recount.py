"""Independent read-only audit of all 13 evaluation panels with NumPy.

Run with paths to unpacked calibration and held results. No training framework,
network, simulator or original sensor cache. The small evaluation index pins
the actual reports so mixing runs cannot produce a plausible new total.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np

LOCKS = Path(__file__).with_name("locks")
ORDER = np.array([3, 2, 4, 1, 5, 0, 6])
BASES = {"test": 2048, "geometry": 1024, "lag_grip": 1024}
VIDEO = ("frozen", "hybrid")


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def body(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("changed file " + path.name)
    return data


def arrays(path, expected):
    with np.load(BytesIO(body(path, expected)), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("repeated array")
        return dict(archive)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dimensions(key):
    if key in BASES:
        return key, "clean", "fp32"
    for name in ("geometry", "lag_grip", ""):
        for alt in ("bf16", "no_wheels"):
            if key == (name + "_" if name else "") + alt:
                return (
                    name or "test",
                    "clean" if alt == "bf16" else alt,
                    "bf16" if alt == "bf16" else None,
                )
    if key in ("wrong_view", "gyro_bias", "masked", "blank"):
        return "test", key, ("fp32" if key in ("wrong_view", "gyro_bias") else None)
    raise ValueError("unknown panel")


def pose_cost(state):
    # Rebuild all five goal costs independently, including wrap at ±pi.
    x, y, yaw = np.moveaxis(state[:, :, -1, :3].astype(float), -1, 0)
    theta = abs((yaw + np.pi) % (2 * np.pi) - np.pi)
    dist = np.stack(
        [np.hypot(x - 1.2, y - lat) for lat in (0, -0.3, -0.15, 0.15, 0.3)], axis=1
    )
    return dist + 0.4 * theta[:, None, :], (dist <= 0.15) & (
        theta[:, None, :] <= np.pi / 12
    )


def choice(mask, rank):
    require(
        mask.ndim == 2
        and mask.shape[1] == 7
        and mask.dtype == bool
        and rank.shape == (len(mask), 5, 7)
        and np.isfinite(rank).all(),
        "invalid rank layout",
    )
    ordered = np.where(mask[:, None, :], rank, np.inf)[:, :, ORDER]
    result = ORDER[np.argmin(ordered, axis=2)]
    result[~mask.any(1)] = -1
    return result.astype("i1")


def flags(picked, contact, goal_cost, arrival):
    require(
        picked.dtype.kind == "i"
        and picked.shape == (len(contact), 5)
        and ((-1 <= picked) & (picked < 7)).all(),
        "invalid selected path",
    )
    # Use a distinct eighth column for abstention. No -1 index wraps.
    iid, goal = np.indices(picked.shape)
    hold = picked < 0
    index = np.where(hold, 7, picked)
    strike = np.pad(contact, ((0, 0), (0, 1)))[iid, index]
    clean = ~(hold | strike)
    base = np.where(contact[:, None], np.inf, goal_cost).min(2)
    reached = np.pad(arrival, ((0, 0), (0, 0), (0, 1)))[iid, goal, index]
    achieved = np.pad(goal_cost, ((0, 0), (0, 0), (0, 1)))[iid, goal, index]
    return dict(
        holds=hold,
        strikes=strike,
        clean=clean,
        useful=clean & (achieved <= base + 0.05),
        terminal=clean & reached,
    )


def threshold(values, support, hits, percent):
    positive = hits.any(1)
    scores = np.where(support & hits, values, 1.0)
    sorted_risk = np.sort(scores[positive].min(1))
    k = (len(sorted_risk) + 1) * percent // 100
    return dict(
        positive_groups=int(positive.sum()),
        rank=k,
        percent=percent,
        value=float(sorted_risk[k - 1]) if k else 0.0,
    )


def verify_levels(folder, info):
    for condition in ("clean", "no_wheels"):
        item = info[condition]
        data = arrays(folder / (condition + ".npz"), item["forecasts"])
        hits = data["contact"]
        require(
            hits.shape == (3072, 7)
            and hits.dtype == bool
            and np.array_equal(hits, data["stamp"] != 65535),
            "calibration contacts",
        )
        levels = item["thresholds"]
        for k, entry in levels["models"].items():
            errors = (
                data[k + ".state"][..., :2].astype(float) - data["physical"][..., :2]
            )
            scale = data.get(k + ".scale", 1.0)
            worst = (np.sqrt(np.sum(errors**2, axis=-1)) / scale).max((1, 2))
            r = entry["radius"]
            require(
                r["n"] == 3072
                and r["rank"] == 2766
                and r["relative"] == (k + ".scale" in data)
                and np.isclose(r["q"], np.sort(worst)[2765], rtol=1e-13, atol=1e-14),
                "position calibration",
            )
            for pct in (1, 5):
                for values, cut in (
                    (data[k + ".probability"], entry["levels"]),
                    (np.clip(data["link"] * 0.5, 0, 1), levels["geometry"]),
                ):
                    require(
                        threshold(values, data["support"], hits, pct) == cut[str(pct)],
                        "calibration rank",
                    )


def masks(rows, name, rules):
    supported = rows["support"]
    yield "support", supported
    for pct in ("1", "5"):
        height = supported & (
            np.clip(0.5 * rows["link"], 0, 1).astype(float)
            < rules["geometry"][pct]["value"]
        )
        risk = supported & (
            rows[name + ".probability"].astype(float)
            < rules["models"][name]["levels"][pct]["value"]
        )
        yield "height" + pct, height
        yield "screen" + pct, risk
        yield "guarded" + pct, height & risk


def compare(ledger, condition, actual):
    require(condition in ledger, "missing trace " + condition)
    record = ledger.pop(condition)
    require(
        actual.dtype == record.dtype
        and actual.shape == record.shape
        and np.array_equal(actual, record),
        "changed trace " + condition,
    )


def verify_actions(data, ledger, rules, analysis):
    hits = data["contact"]
    goal_cost, arrival = pose_cost(data["physical"])
    total = 0
    focus = {}
    for name, m in analysis["models"].items():
        cost = pose_cost(data[name + ".state"])[0]
        ranks = {"endpoint": cost}
        if name != "paired":
            ranks.update(direct=-data[name + ".policy"], latent=data[name + ".search"])
        for mode, mask in masks(data, name, rules):
            prefix = name + "." + mode + "."
            compare(ledger, prefix + "admitted", mask)
            for method, score in ranks.items():
                selected = choice(mask, score)
                compare(ledger, prefix + method, selected)
                total += selected.size
                numbers = m["choices"][mode][method]
                require(
                    numbers["admissions"] == int(mask.sum())
                    and numbers["leaks"] == int((mask & hits).any(1).sum()),
                    "screen total",
                )
                outcomes = flags(selected, hits, goal_cost, arrival)
                for field, value in outcomes.items():
                    require(
                        int(value[:, 0].sum()) == numbers["primary"][field]
                        and int(value[:, 1:].sum()) == numbers["offset"][field],
                        "count " + prefix + method + "." + field,
                    )
                if mode == "guarded1" and method == "endpoint":
                    focus[name] = outcomes
    require(not ledger, "unaccounted decision trace")
    return total, focus


def bootstrap(measured, result):
    a, b = measured["sadl"], measured["paired"]
    comparisons = result["paired"][result["primary"]["key"]]
    rng = np.random.default_rng(4499)
    n = len(a["useful"])
    # Direct indexing is independent of the batch matrix multiply in the study.
    change = np.stack(
        [
            a[k][:, 0].astype(np.int8) - b[k][:, 0]
            for k in ("useful", "terminal", "strikes", "holds")
        ]
    )
    counts = np.empty((4, 4000))
    for j in range(4000):
        sample = rng.integers(0, n, n)
        counts[:, j] = np.sum(change[:, sample], axis=1)
    interval = np.quantile(counts / n, [0.025, 0.975], axis=1)
    for j, key in enumerate(("useful", "terminal", "strike", "held")):
        require(
            dict(
                delta=float(change[j].mean()),
                gain=int((change[j] > 0).sum()),
                loss=int((change[j] < 0).sum()),
                lo=float(interval[0, j]),
                hi=float(interval[1, j]),
            )
            == comparisons[key],
            "paired resampling",
        )
    passed = bool(interval[0, 0] > 0 and change[2].sum() <= 0 and change[3].sum() <= 0)
    require(passed == result["primary"]["passes"], "primary outcome")
    return dict(passes=passed, comparison=comparisons)


def identify(folder, index, part, selection):
    name, fault, precision = dimensions(part)
    record = json.loads(body(folder / "summary.json", index["summaries"][part]))
    require(
        record["models"] == selection
        and record["calibration"] == index["calibration"]
        and record["name"] == part
        and record["version"] == "action-evaluation-1"
        and record["video"] == precision
        and record["fault"] == fault
        and record["part"] == name,
        "wrong panel",
    )
    return record


def paired_precision(official, compact):
    rows = {}
    for k in VIDEO:
        out = {}
        for key in ("endpoint", "latent", "direct", "admitted"):
            label = k + ".guarded1." + key
            a, b = official[label], compact[label]
            mismatch = a != b
            out[key] = dict(
                items=a.size,
                changed=int(mismatch.sum()),
                changed_starts=int(mismatch.any(1).sum()),
            )
            if key != "admitted":
                out[key].update(
                    primary=int(mismatch[:, 0].sum()),
                    holds_added=int(((a[:, 0] >= 0) & (b[:, 0] < 0)).sum()),
                    holds_removed=int(((a[:, 0] < 0) & (b[:, 0] >= 0)).sum()),
                )
        rows[k] = out
    return rows


def run(calibration, archived, path=LOCKS / "evaluation.json"):
    inputs = path.read_bytes()
    index = json.loads(inputs)
    require(
        index["version"] == "outcome-audit-1" and len(index["summaries"]) == 13,
        "need complete evaluation",
    )
    for k in ("primary", "video"):
        body(LOCKS / (k + ".json"), index[k])
    selection = sha256(encode({k: index[k] for k in ("primary", "video")})).hexdigest()
    meta = json.loads(body(calibration / "thresholds.json", index["calibration"]))
    require(meta["selection"] == selection, "wrong fit")
    levels = meta["calibration"]
    verify_levels(calibration, levels)
    seen = {}
    primary = None
    count = {}
    pairs = {}
    reduced = {}
    for part in sorted(index["summaries"]):
        name, fault, precision = dimensions(part)
        folder = archived / part
        record = identify(folder, index, part, selection)
        group = levels["no_wheels" if fault == "no_wheels" else "clean"]
        data = arrays(folder / "outcomes.npz", record["forecasts"])
        saved = arrays(folder / "actions.npz", record["actions"])
        key = record["source"]["source"]
        actual = data["physical"]
        require(
            key != group["source"]["source"]
            and actual.shape == (BASES[name], 7, 4, 5)
            and np.isfinite(actual).all()
            and np.array_equal(data["contact"], data["stamp"] != 65535),
            "physical observations",
        )
        identity = (key, sha256(actual.tobytes() + data["stamp"].tobytes()).hexdigest())
        require(
            identity == seen.setdefault(name, identity),
            "changed outcomes across interventions",
        )
        if precision == "bf16" or part in BASES:
            pair = pairs.setdefault(name, {})
            pair[precision] = {
                k: x
                for k, x in saved.items()
                if k.startswith(("frozen.guarded1.", "hybrid.guarded1."))
            }
        count[part], focus = verify_actions(
            data, saved, group["thresholds"], record["analysis"]
        )
        if part == "test":
            primary = bootstrap(focus, record["analysis"])
    require(
        primary is not None
        and len(seen) == 3
        and len({k[0] for k in seen.values()}) == 3,
        "incomplete study",
    )
    for name in BASES:
        reduced[name] = paired_precision(pairs[name]["fp32"], pairs[name]["bf16"])
    return dict(
        version="recount-1",
        index=sha256(inputs).hexdigest(),
        panels=count,
        total=sum(count.values()),
        primary=primary,
        video=reduced,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("calibration", "archived", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = run(args.calibration, args.archived)
    value = encode(report)
    if args.verify:
        require(args.output.read_bytes() == value, "changed audit")
    else:
        with args.output.open("xb") as stream:
            stream.write(value)
    print(sha256(value).hexdigest(), report["total"], report["primary"]["passes"])


if __name__ == "__main__":
    main()
