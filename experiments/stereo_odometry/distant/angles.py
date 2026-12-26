"""Small robust rotation fits from independent stereo bearings over one translation span."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import radians

import numpy as np

from .. import attitude, audit
from ..path_fit.model import skew
from . import observations, support

FAMILIES = ("rotation", "signed", "epipolar", "joint")
TRIALS = {
    name + suffix: (name, gain)
    for name in FAMILIES
    for suffix, gain in (("_half", 0.5), ("", 1.0))
}


@dataclass(frozen=True)
class System:
    points: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray
    precision: np.ndarray
    units: np.ndarray


def project_jac(ray):
    scale = support.FOCAL / ray[:, 2]
    gradient = np.zeros((len(ray), 2, 3))
    gradient[:, 0, 0] = scale
    gradient[:, 1, 1] = scale
    gradient[:, :, 2] = -scale[:, None] * ray[:, :2] / ray[:, 2:3]
    return gradient


def linear(tracks, pose, family):
    """Pose maps the later camera into the first one. Perturb on its right."""
    if family not in FAMILIES or not np.isfinite(pose).all():
        raise ValueError("bad bearing trial")
    r, t = pose[:3, :3], pose[:3, 3]
    distance = float(np.linalg.norm(t))
    if distance < observations.SPACING - 1e-9:
        raise ValueError("insufficient displacement")
    angular_sd = radians(0.055) * distance
    translation_sd = 0.012 + 0.003 * distance
    p = tracks.anchor
    raw = support.bearings(p)
    rotated = raw @ r
    shift = (t @ r) / support.FB
    # d1 = d0 / (rotated.z - shift.z * d0). Map the second signed
    # disparity to the first exposure before combining the two measurements.
    denom = 1 + tracks.next_disparity * shift[2]
    if np.any(denom < 0.3):
        raise ValueError("invalid disparity conversion")
    second = tracks.next_disparity * rotated[:, 2] / denom
    disparity = 0.5 * (tracks.disparity + second)
    ray = rotated - disparity[:, None] * shift
    if np.any(ray[:, 2] <= 0.25):
        raise ValueError("invalid projection")
    parallax = np.linalg.norm(support.pixel(ray) - support.pixel(rotated), axis=1)
    if family == "rotation":
        ray = rotated
    residual = tracks.current - support.pixel(ray)
    dp = project_jac(ray)
    # d(exp(-omega) r)/d omega = skew(r).
    camera = dp @ skew(ray)
    jd = -(dp @ shift)
    jt = -(dp @ r.T) * (disparity / support.FB)[:, None, None]
    depth_sd = 0.13 + 0.5 * np.abs(tracks.disparity - second)
    base = 0.18**2 * np.broadcast_to(np.eye(2), (len(p), 2, 2))
    noise = base + translation_sd**2 * (jt @ jt.transpose(0, 2, 1))
    depth = jd[:, :, None] * jd[:, None, :]
    units = [angular_sd] * 3
    keep = np.ones(len(p), bool)
    if family == "rotation":
        keep = parallax <= 0.5
        precision = np.linalg.inv(base)
    elif family == "epipolar":
        # Remove the unobservable direction of each unknown depth.
        energy = (jd * jd).sum(axis=1)
        projection = np.eye(2) - depth / np.maximum(energy, 1e-12)[:, None, None]
        variance = np.trace(projection @ noise, axis1=1, axis2=2)
        precision = projection / variance[:, None, None]
    elif family == "signed":
        precision = np.linalg.inv(noise + depth * depth_sd[:, None, None] ** 2)
    else:
        plane = (
            jd[:, :, None] * np.column_stack((np.ones(len(p)), raw[:, :2]))[:, None, :]
        )
        camera = np.concatenate((camera, plane, jt), axis=2)
        units.extend([0.15, 0.25, 0.25] + [translation_sd] * 3)
        precision = np.linalg.inv(base + depth * depth_sd[:, None, None] ** 2)
    return System(
        p[keep], residual[keep], camera[keep], precision[keep], np.asarray(units)
    )


def spread(p):
    return (
        len(p) >= 10
        and support.columns(p) >= 3
        and np.ptp(p[:, 0]) >= 160
        and np.ptp(p[:, 1]) >= 18
    )


@dataclass(frozen=True)
class Update:
    reason: str
    omega: np.ndarray | None = None


def fit(system, distance):
    if not spread(system.points):
        return Update("weak")
    p = system.points
    bins = (p[:, 0] // 64 + 8 * (p[:, 1] // 32)).astype(int)
    spatial = np.minimum(1.0, 4.0 / np.bincount(bins)[bins])
    a = system.jacobian * system.units
    n = a.shape[-1]
    estimate = np.zeros(n)
    residual = system.residual
    precision = system.precision
    try:
        for scale in (4.0, 3.0, 2.5, 2.5, 2.5):
            err = residual - a @ estimate
            loss = np.einsum("ni,nij,nj->n", err, precision, err)
            weight = spatial / (1 + loss / (scale**2))
            atw = a.transpose(0, 2, 1) @ (precision * weight[:, None, None])
            information = np.eye(n) + (atw @ a).sum(axis=0)
            estimate = np.linalg.solve(
                information, np.einsum("nij,nj->i", atw, residual)
            )
        uncertainty = np.trace(np.linalg.inv(information)[:3, :3])
    except np.linalg.LinAlgError:
        return Update("singular")
    error = residual - a @ estimate
    good = np.einsum("ni,nij,nj->n", error, precision, error) <= 9
    if good.sum() < 0.6 * len(good) or not spread(p[good]):
        return Update("inconsistent")
    if not np.isfinite(uncertainty) or uncertainty > 2.4:
        return Update("weak_information")
    omega = estimate[:3] * system.units[:3]
    amount = float(np.linalg.norm(omega))
    if not np.isfinite(amount) or amount > radians(0.20) * distance:
        return Update("departure")
    limit = radians(0.07) * distance
    if amount > limit:
        return Update("limited", omega * (limit / amount))
    return Update("accepted", omega)


def solve(tracks, pose, family):
    if not spread(tracks.anchor):
        return Update("weak")
    return fit(linear(tracks, pose, family), float(np.linalg.norm(pose[:3, 3])))


def adjust(event, family):
    return solve(
        observations.unpack(event["tracks"]), np.asarray(event["pose"]), family
    )


def corrected(delta, update, gain):
    if gain not in (0.5, 1.0):
        raise ValueError("unsupported angular gain")
    if update is None or update.omega is None:
        return delta
    if not observations.valid_transform(delta):
        raise ValueError("rotation update needs accepted motion")
    out = delta.copy()
    out[:3, :3] = delta[:3, :3] @ attitude.exp(gain * update.omega)
    if not observations.valid_transform(out):
        raise ValueError("invalid updated turn")
    return out


def apply(rows, updates, gain):
    if gain not in (0.5, 1.0):
        raise ValueError("unknown update strength")
    output = list(rows)
    values = []
    counts = Counter()
    last = 0
    for index, update in updates:
        if not last < index < len(rows) or not rows[index]["accepted"]:
            raise ValueError("invalid camera update")
        last = index
        counts[update.reason] += 1
        if update.omega is None:
            continue
        before = np.asarray(rows[index]["transform"], float)
        omega = update.omega * gain
        after = corrected(before, update, gain)
        if not np.array_equal(before[:3, 3], after[:3, 3]):
            raise ValueError("modified displacement")
        values.append(float(np.rad2deg(np.linalg.norm(omega))))
        output[index] = dict(rows[index], transform=after.tolist())
    return output, dict(
        intervals=len(rows) - 1,
        opportunities=sum(counts.values()),
        active=len(values),
        causes=dict(counts),
        correction_deg=audit.stats(values),
    )
