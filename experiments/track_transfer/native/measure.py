"""Compare end-to-end forecast costs from an admitted, single-history menu."""

from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
from rover_replay.records import canonical, digest, parse
from .. import audit, recordings, mechanics, predict, network, train
from . import check

WARM = 8
REPEATS = 120
SIZES = (1, 7, 48)


@torch.inference_mode()
def reduced(roster, q):
    """Eager evaluation that omits unused heads and encodes one common history."""
    v = network.encode(q, roster.saturated, roster.commands, network.DESIGNS["teacher"])
    proposed = v["proposals"]
    rates = []
    for model in roster.models["teacher"]:
        _, z = model.encoder(v["sensors"][:1])
        observed = torch.cat((z.flatten(1), v["commands"][:1].flatten(1)), dim=1)
        state = (
            model.start(observed).tanh().expand(len(proposed), -1).contiguous()[None]
        )
        encoded = proposed / model.plan_scale
        rollout, _ = model.gru(encoded, state)
        correction = (
            model.rate(torch.cat((rollout, encoded), dim=2)).tanh() * model.scale
        )
        x = proposed[:, :, 6:9] + correction
        rates.append(torch.clamp(x, min=-model.limit, max=model.limit).numpy())
    pose = mechanics.integrate(predict.velocity(rates))
    return pose, predict.separate(rates, pose)


def work(roster, readers):
    def physical(q):
        return mechanics.integrate(roster.saturated.rates(q)), None

    def full(q):
        paths, spread, _ = roster.learned(q, "teacher", False)
        return paths, spread

    def reader(r, share):
        def run(q):
            y = r(q.history[0], q.control, share=share)
            return y.pose, y.spread[:, -1]

        return run

    return dict(
        saturated=physical,
        eager=full,
        lean=lambda q: reduced(roster, q),
        standard=reader(readers["standard"], False),
        standard_shared=reader(readers["standard"], True),
        rational=reader(readers["rational"], False),
        rational_shared=reader(readers["rational"], True),
    )


def stats(times):
    return dict(
        n=len(times),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        p99_ms=float(np.percentile(times, 99)),
        max_ms=float(max(times)),
    )


def bench(methods, request, style, n, reverse, repeat=REPEATS):
    rng = np.random.default_rng(4792)
    rows = rng.integers(len(request.control), size=repeat + WARM)
    times = {k: [] for k in methods}
    records = []
    counts = []
    peak = 0.0
    for i, index in enumerate(rows):
        q = check.menu(request, index, n, style)
        order = list(methods)
        rng.shuffle(order)
        if reverse:
            order.reverse()
        outputs = {}
        for name in order:
            f = methods[name]
            start = time.perf_counter_ns()
            pose, spread = f(q)
            elapsed = (time.perf_counter_ns() - start) * 1.0e-6
            outputs[name] = (pose, spread)
            if i >= WARM:
                times[name].append(elapsed)
        if i >= WARM:
            counts.append(check.distinct(q.control))
        reference, sigma = outputs["eager"]
        stamp = {
            "history": digest(q.history[0].tobytes()),
            "control": digest(q.control.tobytes()),
        }
        for name, (trajectory, s) in outputs.items():
            recordings.measure(trajectory, (n, 20, 3))
            raw = trajectory.tobytes()
            if name != "saturated":
                recordings.measure(s, (n,))
                raw += s.tobytes()
                dist = np.linalg.norm(
                    trajectory[:, :, :2] - reference[:, :, :2], axis=2
                )
                angle = abs(recordings.wrap(trajectory[:, :, 2] - reference[:, :, 2]))
                peak = max(
                    peak,
                    float(dist.max()),
                    float(angle.max()),
                    float(abs(sigma - s).max()),
                )
                if peak > check.LIMIT:
                    raise ValueError("menu implementation drift " + name)
            stamp[name] = digest(raw)
        for math in check.MATH:
            if stamp[math] != stamp[math + "_shared"]:
                raise ValueError("sharing changed a timed proposal")
        records.append(stamp)
    measured = {name: stats(sample) for name, sample in times.items()}
    return dict(
        identity=digest(canonical(records)),
        maximum_absolute=peak,
        mean_updates=float(np.mean(counts)),
        times=measured,
    )


def verify(entry, models, args):
    if (
        entry.get("format") != "recorded-motion-parity-1"
        or entry.get("selection") != args.expected
        or entry.get("archives") != models
        or entry.get("source") != check.fingerprint()
        or entry.get("totals") != check.summarize(entry["panels"])
        or entry["maximum"] != check.LIMIT
    ):
        raise ValueError("parity must be checked before timing")


def main():
    p = check.cli(__doc__)
    p.add_argument("--parity", type=Path, required=True)
    p.add_argument("--identity", required=True)
    a = p.parse_args()
    roster, models, archives = check.load(a)
    verify(parse(audit.verified(a.parity, a.identity)), archives, a)
    request = recordings.load(a.data, "dev").request
    functions = work(roster, models["teacher"])
    results = {}
    for reverse in (False, True):
        for style in check.MENUS[:: (-1 if reverse else 1)]:
            for n in SIZES[:: (-1 if reverse else 1)]:
                key = style + "-" + str(n)
                item = bench(functions, request, style, n, reverse)
                if reverse and item["identity"] != results[key][0]["identity"]:
                    raise ValueError("clock or order changed outputs")
                results.setdefault(key, []).append(item)
                print(
                    key,
                    reverse,
                    *[round(x["median_ms"], 4) for x in item["times"].values()],
                    flush=True,
                )
    summary = dict(
        format="recorded-motion-host-1",
        parity=a.identity,
        timings=results,
        warmups=WARM,
        measurement_source=digest(Path(__file__).read_bytes()),
    )
    print(train.write(a.output, canonical(summary), False))


if __name__ == "__main__":
    main()
