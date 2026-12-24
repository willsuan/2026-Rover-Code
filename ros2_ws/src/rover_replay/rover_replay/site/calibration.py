"""Static two-parameter calibration of the inert 12-bit ambient logger fixture."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from statistics import fmean, variance

from ..records import finite, identifier, natural

ADC_MAX = 4095
QUANT_VAR = 1 / 12
REPEATS = 9


def fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names.split()):
        raise ValueError("ambient fields")


def counts(data):
    if not isinstance(data, list) or len(data) != REPEATS:
        raise ValueError("ambient reference replicates")
    for value in data:
        natural(value, 0, ADC_MAX)
    return data


@dataclass(frozen=True)
class Fit:
    center_c: float
    center_count: float
    gain: float
    extent: tuple[float, float]
    sxx: float
    signal_var: float
    point_var: float
    common_u_c: float
    check_delta_c: float

    def convert(self, count):
        return self.center_c + (count - self.center_count) / self.gain

    def budget(self, count, tail):
        """First-order inverse propagation about the centered reference."""
        dx = self.convert(count) - self.center_c
        # Separate quantization from repeatability. A median is not assumed
        # to improve either one for correlated or slowly changing readings.
        noise = max(QUANT_VAR, self.signal_var, variance(tail))
        return dict(
            reference_common=self.common_u_c,
            fit_center=sqrt(self.point_var / 5) / self.gain,
            fit_slope=abs(dx) * sqrt(self.point_var / self.sxx) / self.gain,
            repeatability=sqrt(noise - QUANT_VAR) / self.gain,
            quantization=sqrt(QUANT_VAR) / self.gain,
            drift_allowance=self.check_delta_c / sqrt(3),
        )


def points(rows, n):
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError("ambient reference levels")
    for p in rows:
        fields(p, "id ms reference_c counts")
        identifier(p["id"])
        natural(p["ms"])
        if not finite(p["reference_c"]) or not -60 <= p["reference_c"] <= 90:
            raise ValueError("ambient reference temperature")
        counts(p["counts"])


def fit(doc):
    """Hold all six check levels out of the line and its covariance."""
    fields(
        doc,
        "format run epoch source boot id reference point_u_c common_u_c fit before after",
    )
    if doc["format"] != "ambient-linear-1":
        raise ValueError("ambient calibration version")
    for k in ("run", "source", "boot", "id", "reference"):
        identifier(doc[k])
    natural(doc["epoch"], 1)
    for k in ("point_u_c", "common_u_c"):
        if not finite(doc[k]) or not 0 < doc[k] <= 1:
            raise ValueError("ambient reference uncertainty")
    rows, pre, post = doc["fit"], doc["before"], doc["after"]
    points(rows, 5)
    points(pre, 3)
    points(post, 3)
    all_rows = rows + pre + post
    if len({p["id"] for p in all_rows}) != len(all_rows):
        raise ValueError("reused calibration point")
    flags = set()
    times = [p["ms"] for p in all_rows]
    if times != sorted(set(times)):
        flags.add("reference_time")
    if any(any(v in (0, ADC_MAX) for v in p["counts"]) for p in all_rows):
        flags.add("reference_saturation")
    x = [p["reference_c"] for p in rows]
    y = [fmean(p["counts"]) for p in rows]
    checks = [p["reference_c"] for p in pre]
    if (
        checks != [p["reference_c"] for p in post]
        or checks != sorted(set(checks))
        or any(t in x or not x[0] < t < x[-1] for t in checks)
        or any(b - a < 5 for a, b in zip(checks, checks[1:]))
    ):
        flags.add("check_placement")
    if x[-1] - x[0] < 30 or any(b - a < 5 for a, b in zip(x, x[1:])):
        flags.add("reference_span")
    if any(b <= a for a, b in zip(y, y[1:])):
        flags.add("nonmonotone_response")
    stats = dict(
        reference=doc["reference"],
        id=doc["id"],
        fit_counts=y,
        levels_c=x,
        point_u_c=doc["point_u_c"],
        common_u_c=doc["common_u_c"],
    )
    if flags:
        return None, stats, flags
    center, signal = fmean(x), fmean(y)
    sxx = fsum((v - center) ** 2 for v in x)
    gain = fsum((a - center) * (b - signal) for a, b in zip(x, y)) / sxx
    if not 10 <= gain <= 100:
        return None, stats, {"gain"}
    residuals = [v - signal - gain * (k - center) for k, v in zip(x, y)]
    repeated = [variance(p["counts"]) for p in all_rows]
    signal_var = max(QUANT_VAR, fmean(repeated[:5]))
    lack_of_fit = fsum(r * r for r in residuals) / 3
    point_var = max(lack_of_fit, signal_var / REPEATS + (gain * doc["point_u_c"]) ** 2)
    residuals_c = [d / gain for d in residuals]
    if max(map(abs, residuals_c)) > 0.20:
        flags.add("linearity")
    if sqrt(max(repeated)) / gain > 0.15:
        flags.add("reference_scatter")
    diagnostics = []
    for a, b in zip(pre, post, strict=True):
        # References in each pair use the same indicated temperature.
        errors = []
        for p in (a, b):
            reading = fmean(p["counts"])
            if not y[0] <= reading <= y[-1]:
                flags.add("check_range")
            errors.append(center + (reading - signal) / gain - p["reference_c"])
        delta = errors[1] - errors[0]
        if max(map(abs, errors)) > 0.25:
            flags.add("blind_reference")
        if abs(delta) > 0.20:
            flags.add("drift")
        diagnostics.append(
            dict(
                reference_c=a["reference_c"],
                before_c=errors[0],
                after_c=errors[1],
                change_c=delta,
            )
        )
    allowance = max(abs(r["change_c"]) for r in diagnostics)
    result = Fit(
        center,
        signal,
        gain,
        (y[0], y[-1]),
        sxx,
        signal_var,
        point_var,
        doc["common_u_c"],
        allowance,
    )
    stats.update(
        center_c=center,
        center_count=signal,
        counts_per_c=gain,
        offset_count=signal - gain * center,
        covariance_center_gain=[[point_var / 5, 0.0], [0.0, point_var / sxx]],
        fit_residuals_c=residuals_c,
        repeat_sd_counts=sqrt(signal_var),
        checks=diagnostics,
        range_counts=list(result.extent),
    )
    return result, stats, flags
