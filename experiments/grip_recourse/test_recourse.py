"""Decision boundaries, physical accounting and camera-only data flow."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import io
import math
import sys

import cv2 as cv
import numpy as np
import pytest
from active_grasp import tail
from arm_futures import trial as prior
from rover_replay.records import canonical, digest, parse

from . import demo, reader as R, score, trial as T


@pytest.fixture(scope="module")
def readers():
    cv.setNumThreads(1)
    return T.estimate.Readers.load()


@pytest.fixture(scope="module")
def observed(readers):
    # A former release start is a development fixture only. No new held seed.
    item = prior.fixture("appearance", 0)
    views = T.cameras(item, "appearance")["nominal"]
    point = T.marker(item.seed)
    plan = R.review(views, readers, point)
    assert plan.baseline.reason == "leverage" and plan.baseline.frames == 5
    assert len(plan.candidates) >= 2
    return item, views, point, plan


def test_existing_grips_and_wrong_objects_cannot_be_changed(readers, monkeypatch):
    def forbidden(*args):
        pytest.fail("no retries allowed")

    monkeypatch.setattr(R, "alternatives", forbidden)
    for part in ("matched", "negative"):
        item = prior.fixture(part, 0)
        point = T.marker(item.seed)
        views = T.cameras(item, part)["nominal"]
        baseline, primary = R.original(views, readers, point)
        plan = R.review(views, readers, point)
        assert baseline.proposed == (part == "matched")
        assert plan.commands() == dict.fromkeys(
            R.METHODS, primary.release if primary else baseline
        )
        assert not plan.origin
        if part == "negative":
            monkeypatch.setattr(T.T, "launch", forbidden)
            assert T.execute(item, {"nominal": plan.commands()}, point) == {}


def test_pre_veto_measurements_do_not_enter_any_command(observed):
    _, _, _, plan = observed
    raw = plan.record()
    first = raw["withheld"]["pick"]["chosen"]
    assert raw["choices"]["original"] is None
    assert not plan.commands()["original"].proposed
    for d in plan.candidates:
        measured = d.choice.release.choice.pick.chosen
        assert (first["index"], first["pixel"]) != (measured.index, measured.pixel)
        assert math.dist(measured.point[:2], first["point"][:2]) >= R.MIN_SEPARATION
        assert d.lever_lower >= R.P.MIN_LEVER
        assert d.choice.release.frames == 5
        assert math.isfinite(d.margin)
        assert len(d.support) == 6
    assert sum(plan.counts.values()) == 2 * plan.counts["returns"]


def test_recorded_case_has_no_simulator_or_post_lift_input(
    observed, monkeypatch, tmp_path
):
    _, views, point, plan = observed
    demo.capture(tmp_path, views, False)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(prior, "launch", lambda *a: pytest.fail("attempted physics"))
    doc = R.inspect(tmp_path, point)
    assert doc["approval"] is False and doc["scope"] == "offline-diagnostic"
    assert canonical(doc["choices"]) == canonical(plan.record()["choices"])
    assert "history" not in doc and "results" not in doc
    with pytest.raises(ValueError):
        R.inspect(tmp_path, [13, 0])


def test_no_future_samples_in_a_five_exposure_retry(readers, observed):
    _, (spec, rgb, z), marker, plan = observed
    changed = rgb.copy()
    changed[:, 5:] ^= 1
    z = z.copy()
    z[:, 5:] += np.float32(0.001)
    buf = io.BytesIO()
    np.savez(buf, rgb=changed, depth=z)
    views = (dict(spec, sha256=digest(buf.getvalue())), changed, z)
    new = R.review(views, readers, marker)
    assert canonical(new.record()) == canonical(plan.record())


def test_invalid_late_record_fails_integrity_even_for_short_decisions(
    readers, observed
):
    _, (spec, rgb, z), marker, _ = observed
    changed = rgb.copy()
    changed[:, 5:] = 255 - changed[:, 5:]
    buf = io.BytesIO()
    np.savez(buf, rgb=changed, depth=z)
    views = (dict(spec, sha256=digest(buf.getvalue())), changed, z)
    with pytest.raises(ValueError, match="scene_changed"):
        R.review(views, readers, marker)


def test_perturbations_measure_sensitivity_without_replacing_contact(observed):
    d = observed[-1].candidates[0].choice.release
    original = d.choice.pick.chosen
    alternates = list(R.jittered(original))
    assert len(alternates) == len(R.TESTS) == 6
    for q in alternates[:4]:
        assert q.angle == original.angle
        assert math.isclose(math.dist(q.point, original.point), R.JITTER)
    for q in alternates[4:]:
        assert q.point == original.point
        assert math.isclose(abs(q.angle - original.angle), R.ROTATE)
    assert all(q.pixel == original.pixel for q in alternates)


def test_strict_requires_all_six_and_an_accuracy_margin(observed):
    item = observed[-1].candidates[0]
    costly = replace(
        item, choice=replace(item.choice, error_mm=5.2), support=(True,) * 6
    )
    sensitive = replace(
        item, choice=replace(item.choice, error_mm=0.0), support=(False,) + (True,) * 5
    )
    result = R.indices((sensitive, costly))
    assert result["ranked"] == result["robust"] == 1 and result["strict"] is None
    assert R.indices((sensitive,))["robust"] is None
    assert R.indices(()) == dict.fromkeys(R.METHODS)
    with pytest.raises(ValueError):
        replace(item, support=(True,) * 5)


def test_both_independent_center_intervals_are_required():
    direct = tail.Offset(0.006, 0.0002)
    assert R.tail_agreement(dict(learned=direct, direct=direct))
    for bad in (None, tail.Offset(0.005, 0.0005), tail.Offset(0.006, 0.013)):
        assert not R.tail_agreement(dict(learned=bad, direct=direct))


def test_early_held_contact_remains_in_the_denominator(readers, observed):
    item, _, _, _ = observed
    row, _ = T.evaluate(0, item, "appearance", readers)
    parsed = parse(canonical(row))
    assert np.array_equal(T.vector(row, "appearance"), T.vector(parsed, "appearance"))
    summary = score.group([parsed], "nominal")
    assert summary["methods"]["original"]["holds"] == 1
    assert summary["methods"]["ranked"]["holds"] == 0
    assert len(row["results"]) == len(
        {canonical(v) for v in row["observations"]["nominal"]["commands"].values() if v}
    )
    mutated = deepcopy(parsed)
    snapshot = mutated["observations"]["nominal"]
    snapshot["plan"]["choices"]["ranked"] = None
    with pytest.raises(ValueError):
        T.vector(mutated, "appearance")
    mutated["receipt"] = digest(canonical(mutated["observations"]))
    with pytest.raises(ValueError):
        T.vector(mutated, "appearance")
    mutated = deepcopy(parsed)
    y = next(iter(mutated["results"].values()))
    y["verified"] = not y["verified"]
    with pytest.raises(ValueError):
        T.vector(mutated, "appearance")


def test_missing_approach_evidence_cannot_add_a_contact(readers, observed, monkeypatch):
    _, views, point, plan = observed

    def unsupported(*args):
        raise ValueError("camera support missing")

    monkeypatch.setattr(R.contrast, "observe", unsupported)
    held = R.review(views, readers, point)
    assert held.baseline == plan.baseline
    assert all(not d.proposed for d in held.commands().values())
    assert held.counts["measurement"] == 1


def test_no_overlap_between_pilot_and_measured_requests():
    seeds = set()
    for pilot in (True, False):
        for part, n in T.SIZES.items():
            for i in range(12 if pilot else n):
                seed = T.fixture(part, i, pilot).seed
                assert seed not in seeds
                seeds.add(seed)
                assert np.linalg.norm(T.marker(seed)) <= 12
                assert np.array_equal(T.marker(seed), T.marker(seed))
    assert len(seeds) == sum(T.SIZES.values()) + 12 * len(T.SIZES)
