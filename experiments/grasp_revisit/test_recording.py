"""Keep the initial measurement independent of the later burst and simulation."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
import io
import cv2
import numpy as np
import pytest
from grip_depth import active, pair_review, clearance_trial, scene
from . import recording as R, policy as P, trial


@pytest.fixture(scope="module")
def sample():
    cv2.setNumThreads(1)
    spec, raw = trial.Scene(41353000, "empty", "holes").images()
    with np.load(io.BytesIO(raw)) as f:
        return spec, f["rgb"], f["depth"]


def test_original_offsets_unchanged_and_new_ones_bounded():
    assert active.shifts(False, False) == (0.024, 0.0)
    assert active.shifts(True, False) == (0.024, 0.0, 0.032, -0.016, -0.032)
    assert all(x == 0.0 or 0.01 <= abs(x) <= 0.032 for x in active.shifts(True, True))
    with pytest.raises(ValueError):
        active.shifts(False, True)


def test_long_recording_has_same_first_observation(tmp_path, sample):
    spec, rgb, z = sample
    reg = R.prepare(spec, rgb, z)
    assert reg.first_ms == 90 and reg.last_ms == 170
    assert reg.missing > 0.16
    first, raw = pair_review.encoded_fixture(
        41353000, "holes", "pick", False, barriers=()
    )
    with np.load(io.BytesIO(raw)) as arrays:
        base = pair_review.prepare(first, arrays["rgb"], arrays["depth"])
    for x, y in zip(base, reg.initial, strict=True):
        np.testing.assert_array_equal(x.image.depth, y.image.depth)
        assert x.candidate.pixel == y.candidate.pixel
    R.fixture(tmp_path, 41353000, "holes", "empty", "pick")
    R.fixture(tmp_path, 41353000, "holes", "empty", "pick", verify=True)
    with pytest.raises(ValueError):
        pair_review.read_arrays(tmp_path / "frames.npz", spec["sha256"])
    before = R.prepare(
        spec,
        *pair_review.read_arrays(
            tmp_path / "frames.npz", spec["sha256"], extended=True
        ),
    )
    assert before.missing == reg.missing


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "after",
        "calibration",
        "epoch",
        "source",
        "moved",
        "schema",
        "sequence",
        "repeat",
        "shift",
        "truncated",
    ],
)
def test_broken_second_interval_never_silently_borrows_the_first(sample, issue):
    source, image, depth = sample
    spec = deepcopy(source)
    a = image.copy()
    z = depth.copy()
    row = spec["frames"][1][-1]
    if issue == "missing":
        spec.pop("first_ms")
    elif issue == "after":
        spec["first_ms"] = 100
    elif issue == "calibration":
        row["calibration_id"] = "other"
    elif issue == "epoch":
        row["epoch"] += 1
    elif issue == "source":
        row["sensor_id"] = "other"
    elif issue == "moved":
        row["settled"] = False
    elif issue == "schema":
        spec["schema"] = pair_review.FORMAT
    elif issue == "sequence":
        row["seq"] += 1
    elif issue == "repeat":
        a[1, 8] = a[1, 3]
        z[1, 8] = z[1, 3]
    elif issue == "shift":
        a[1, 8, :60] = 255
    elif issue == "truncated":
        a = a[:, :-1]
    with pytest.raises(ValueError):
        R.prepare(spec, a, z)


@pytest.mark.parametrize(
    "reason",
    [
        "identity",
        "surface",
        "landing",
        "registration",
        "geometry_disagreement",
        "observed",
    ],
)
def test_no_retry_for_unrelated_refusal(reason):
    d = P.Inspection(5, active.Choice(None, reason), None, reason, reason)
    assert P.finish(d, 0.9, None, lambda: pytest.fail("unexpected next image")) is d


def test_bounded_retry_and_consistency(sample):
    r = R.prepare(*sample)
    a = P.Inspection(
        5, active.Choice(None, "clearance"), None, "clearance", "clearance"
    )
    assert not P.requests_more(a, 0.159)
    assert P.requests_more(a, 0.16)
    assert P.aligned(r.initial, r.final)
    with pytest.raises(ValueError):
        P.finish(a, 0.2, r.initial, lambda: (r.final, a))
    with pytest.raises(ValueError):
        P.requests_more(replace(a, frames=9), 0.8)
    with pytest.raises(ValueError):
        P.requests_more(a, float("nan"))
    with pytest.raises(ValueError):
        P.aligned(r.initial, r.final[::-1])
    changed = replace(r.final[0], image=replace(r.final[0].image, focal=160.0))
    with pytest.raises(ValueError, match="calibration"):
        P.aligned(r.initial, (changed, r.final[1]))


def test_observation_format_and_no_answer(sample):
    spec, _, depth = sample
    assert not set(("label", "seed", "case", "style", "obstacles", "target")) & set(
        spec
    )
    with pytest.raises(ValueError):
        P.missing_fraction(depth)
    with pytest.raises(ValueError):
        P.missing_fraction(depth[:, :5].astype(float))
    bad = depth[:, :5].copy()
    bad[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        P.missing_fraction(bad)
    with pytest.raises(ValueError):
        trial.use(spec, b"changed images", None)
    assert "holes" in scene.DISTORTIONS and "empty" in clearance_trial.CASES
