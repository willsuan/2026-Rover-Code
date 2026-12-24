"""Read an inert ambient trace. No fitted value is accepted from a caller."""

from __future__ import annotations

from math import sqrt, fsum
from statistics import median

from ..records import canonical, digest, identifier, natural, parse
from . import calibration as C

FORMAT = "ambient-counts-1"
SAMPLES = 21
PERIOD = 1000
ALPHA = 0.25
SHARED = ("run", "epoch", "source", "boot")
VISIT = ("run", "site", "subject", "epoch", "capture", "source")


def package(reference: bytes, acquisition: bytes):
    """Both source files survive byte-for-byte, including spaces and line endings."""
    for data in (reference, acquisition):
        if not 0 < len(data) <= 65536:
            raise ValueError("ambient file size")
    return (
        canonical(
            dict(
                format=FORMAT,
                reference=reference.decode("utf-8"),
                acquisition=acquisition.decode("utf-8"),
            )
        )
        + b"\n"
    )


def unpack(packet):
    C.fields(packet, "format reference acquisition")
    if packet["format"] != FORMAT:
        raise ValueError("ambient bundle format")
    data = []
    for k in ("reference", "acquisition"):
        if not isinstance(packet[k], str):
            raise ValueError("ambient original text")
        raw = packet[k].encode("utf-8")
        if not 0 < len(raw) <= 65536:
            raise ValueError("ambient file size")
        data.append(raw)
    return tuple(data)


def filters(values):
    """Causal comparisons on an unbroken trace. A full median needs five samples."""
    smooth = None
    for i, y in enumerate(values):
        smooth = y if smooth is None else ALPHA * y + (1 - ALPHA) * smooth
        yield dict(
            raw=y, median5=median(values[i - 4 : i + 1]) if i >= 4 else None, ema=smooth
        )


def check_stream(data, cal, capture):
    C.fields(
        data,
        "format run epoch site subject capture source boot calibration reference_sha256 samples",
    )
    if (
        data["format"] != "ambient-logger-1"
        or not isinstance(data["samples"], list)
        or len(data["samples"]) > 128
    ):
        raise ValueError("ambient trace format")
    for k in (*VISIT, "boot", "calibration"):
        if k == "epoch":
            natural(data[k], 1)
        else:
            identifier(data[k])
    if (
        any(data[k] != cal[k] for k in SHARED)
        or data["calibration"] != cal["id"]
        or any(
            type(data[k]) is not type(capture[k]) or data[k] != capture[k]
            for k in VISIT
        )
    ):
        raise ValueError("cross_site_instrument")
    for r in data["samples"]:
        C.fields(r, "sequence ms received_ms count status")
        for k in ("sequence", "ms", "received_ms"):
            natural(r[k])
        if r["count"] is not None:
            natural(r["count"], 0, C.ADC_MAX)
        identifier(r["status"])


def evaluate(packet, capture):
    ref, raw = unpack(packet)
    cal, data = parse(ref), parse(raw)
    fit, stats, flags = C.fit(cal)
    check_stream(data, cal, capture)
    if data["reference_sha256"] != digest(ref):
        raise ValueError("changed reference data")
    samples = data["samples"]
    if len(samples) != SAMPLES:
        flags.add("sample_count")
    natural(capture["ms"])
    pre = cal["before"][-1]["ms"]
    post = cal["after"][0]["ms"]
    if (
        not samples
        or samples[-1]["ms"] != capture["ms"]
        or not pre < capture["ms"] < post
        or post - pre > 1_800_000
    ):
        flags.add("capture_time")
    previous = None
    times = []
    values = []
    problems = []
    for i, r in enumerate(samples):
        t, q = r["ms"], r["count"]
        reasons = set()
        if not pre < t <= r["received_ms"] < post:
            reasons.add("bracket")
        if not 0 <= r["received_ms"] - t <= 200:
            reasons.add("latency")
        if previous is not None:
            if r["sequence"] != previous["sequence"] + 1:
                reasons.add("sequence")
            if abs(t - previous["ms"] - PERIOD) > 50:
                reasons.add("period")
            if r["received_ms"] <= previous["received_ms"]:
                reasons.add("arrival_order")
        previous = r
        if r["status"] != "ok":
            reasons.add("status")
        if q is None:
            reasons.add("missing_count")
        elif q in (0, C.ADC_MAX):
            reasons.add("saturation")
        elif fit is not None and not fit.extent[0] <= q <= fit.extent[1]:
            reasons.add("range")
        if reasons:
            problems.append(dict(index=i, flags=sorted(reasons)))
            flags.update(reasons)
        times.append(r["received_ms"] - t)
        values.append(q)
    derived = {}
    if not flags and fit is not None:
        tail = values[-9:]
        if (max(tail) - min(tail)) / fit.gain > 0.60 or abs(
            median(tail[:3]) - median(tail[-3:])
        ) / fit.gain > 0.20:
            flags.add("unsettled")
        units = [fit.convert(v) for v in values]
        selected = list(filters(units))[-1]
        value = selected["median5"]
        budget = fit.budget(median(values[-5:]), tail)
        u = sqrt(fsum(q * q for q in budget.values()))
        if u > 0.20:
            flags.add("uncertainty")
        derived = dict(estimators_c=selected, components_c=budget, standard_u_c=u)
    else:
        value = u = None
    reading = dict(
        sensor=data["source"],
        calibration=data["calibration"],
        quantity="ambient_temperature",
        unit="degC",
        value=None if flags else value,
        uncertainty=None if flags else u,
        quality="withheld" if flags else "measured",
    )
    detail = dict(
        format=FORMAT,
        boot=data["boot"],
        reference_sha256=digest(ref),
        acquisition_sha256=digest(raw),
        samples=len(samples),
        peak_delay_ms=max(times, default=None),
        rejected=problems,
        fit=stats,
        derived=derived,
    )
    return dict(values=reading, flags=sorted(flags), instrument=detail)


def claims(packet, capture, quality):
    """One accepted reference per revision and one capture per observed sample."""
    evidence = evaluate(packet, capture)
    if canonical(evidence) != canonical(quality):
        raise ValueError("ambient calculation changed")
    _, acquisition = unpack(packet)
    stream = parse(acquisition)
    ref = evidence["instrument"]["reference_sha256"]
    sensor = stream["source"]
    cal = digest(canonical([sensor, stream["calibration"]]))
    yield "calibration-" + cal, canonical(dict(sha256=ref))
    # Repeated or malformed rows in one capture are retained as invalid
    # evidence. Their sequence slots cannot be relabeled as another site.
    for seq in sorted({s["sequence"] for s in stream["samples"]}):
        slot = digest(canonical([sensor, stream["boot"], seq]))
        yield "reading-" + slot, canonical(capture)
