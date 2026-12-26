from dataclasses import replace
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from table_witness import fixture as bench
from table_witness.measure import Change
from . import calibrate, source as X, support as P, reader as Y


def test_original_pixels_are_never_in_a_wider_packet():
    pixels = P.image_ids()
    P.validate(pixels)
    assert len(pixels) == 2 * (P.WIDE**2 - P.NATIVE**2)
    for width in P.WIDTHS:
        inside = pixels[P.inside(pixels, width)]
        assert len(inside) == 2 * (width**2 - P.NATIVE**2)
        for fault in X.SHIFTS:
            mask, shifted = X.alter(inside, width, fault)
            assert len(shifted) == mask.sum()
            P.validate(shifted, width)
    for bad in (
        np.array([128 * P.WIDE + 129]),
        pixels[::-1],
        np.array([3, 3]),
        np.array([-1]),
        np.array([2 * P.WIDE**2]),
        np.array([1.5]),
    ):
        with pytest.raises(ValueError):
            P.validate(bad)


def test_unchanged_ray_pitch_and_projection():
    old = np.arange(P.WIDE**2, dtype=np.int32)
    old = old[P.inside(old, P.NATIVE)]
    cameras = bench.surveyed()
    for c in cameras:
        origin, world = P.directions(c, old)
        eye, directions, norms = X.I.rays(c)
        assert np.array_equal(eye, X.I.ORIGIN + origin)
        assert np.array_equal((world / norms[:, None]).ravel(), directions)
    delta = X.F.rotation(0.015)
    pixels = P.image_ids()[::101]
    xy, z = P.project(cameras, pixels)
    other, moved = P.project([bench.shift(c, delta) for c in cameras], pixels)
    assert np.max(np.abs(delta.apply(xy) - other)) < 1e-9
    assert np.max(np.abs(moved - z)) < 1e-12


def test_source_noise_is_identical_at_shared_angles():
    cv.setNumThreads(1)
    pixels = P.image_ids()[::97]
    subset = pixels[::3]
    all_draws = X.noise(pixels, 923, "holes")
    selected = X.noise(subset, 923, "holes")
    for j in range(2):
        where = np.isin(pixels[P.eye(pixels) == j], subset)
        for frame in range(P.BURST):
            clean = np.full(len(where), 0.62)
            wide = X.readout(clean, all_draws[j][frame])
            narrow = X.readout(clean[where], selected[j][frame])
            assert np.array_equal(wide[where], narrow, equal_nan=True)


def test_positive_support_requires_agreeing_range_samples():
    y = np.nan
    z = np.array(
        [
            [y, y, y, y, y],
            [0.5, y, y, y, y],
            [0.5, y, 0.5, y, y],
            [0.5, y, 0.5, 0.61, 0.59],
            [0.5, 0.501, 0.505, 0.48, 0.47],
        ]
    ).T
    plane = np.full(5, 0.5)
    assert P.positive(z, plane).tolist() == [False, False, True, False, True]
    with pytest.raises(ValueError):
        P.positive(z[:-1], plane)
    for invalid in (-1.0, 0.0, np.inf):
        with pytest.raises(ValueError):
            P.positive(np.full_like(z, invalid), plane)


def test_absent_survey_returns_cannot_issue_boundaries():
    depth = np.full((P.BURST, len(P.image_ids())), np.nan, np.float32)
    references = P.calibrate(bench.surveyed(), depth)
    for d in references.values():
        assert all(v["limit_mm"] is None for v in d["sides"])
        assert d["retained_per_eye"] == [0, 0]


def test_issued_survey_and_independent_geometric_check():
    cameras, depth, checks = X.calibration()
    survey = calibrate.observed(cameras, depth)
    audit = calibrate.audit(survey, checks)
    assert audit["survey"] == Y.ISSUED
    assert all(x["max_m"] < 1e-8 for x in checks)
    assert audit["signed_limit_errors_mm"]["160"] == [None] * 4
    _, plans = Y.survey()
    assert len(plans[160].pixels) == 0 < len(plans[P.PRIMARY].pixels)
    for width, strip in plans.items():
        P.validate(strip.pixels, width)


def test_rotating_outline_and_lenses_together_preserves_empty_measurements():
    model, data = X.empty()
    sim = SimpleNamespace(model=model)
    window = tuple((i, data) for i in range(P.BURST))
    saved = data.geom_xpos.copy()
    cameras, plans = Y.survey()
    pixels = plans[P.PRIMARY].pixels
    draws = X.noise(pixels, 555, "holes")
    angle = X.F.LARGE
    moved = [bench.shift(c, X.F.rotation(angle)) for c in cameras]

    def render(delta, poses):
        altered = X.shifted_table(sim, window, delta)
        return X.expose(model, altered, poses, pixels, draws, audit=True)[0]

    assert np.array_equal(render(0, cameras), render(angle, moved), equal_nan=True)
    assert np.array_equal(render(0, moved), render(-angle, cameras), equal_nan=True)
    assert np.array_equal(saved, data.geom_xpos)


def example():
    # Two eyes observing each of three distinct locations on one face.
    plan = P.Strip(
        224,
        np.array([4200, 4300, 4400, 4200 + 65536, 4300 + 65536, 4400 + 65536]),
        np.array([[-1.0, 3.0], [-1.0, 27.0], [-1.0, 51.0]] * 2),
        np.full(6, 0.65),
        np.ones(6, dtype=int),
        np.zeros(6),
    )
    return plan, np.full((5, 6), 0.65)


def test_grouped_contradictions_and_correlated_duplicates():
    plan, depth = example()
    incorrect = Change((4.0, 0.0))
    data = P.diagnostic(plan, depth, incorrect)
    assert data["candidate"] == dict(contradictions=6, outside=3, near=0)
    assert data["identity"] == dict(contradictions=0, outside=0, near=3)
    decisions = P.policy(data, "supports_correction")
    assert all(decisions.values())
    depth[:, [1, 2, 4, 5]] = np.nan
    reduced = P.diagnostic(plan, depth, incorrect)
    assert reduced["candidate"]["outside"] == 1
    vote = P.policy(reduced, "ambiguous")
    assert vote["any_point"] and not vote["grouped"] and vote["strict"]


def test_strict_positive_and_combined_vote_are_distinct():
    plan, depth = example()
    reversed_plan = replace(plan, xy=plan.xy + (4.0, 0.0))
    correct = Change((-4.0, 0.0))
    data = P.diagnostic(reversed_plan, depth, correct)
    assert not any(P.policy(data, "ambiguous").values())
    veto = P.policy(data, "supports_identity")
    assert veto["hybrid"] and veto["strict_hybrid"] and not veto["strict"]
    unknown = P.diagnostic(plan, depth * np.nan, correct)
    vote = P.policy(unknown, "supports_correction")
    assert vote["strict"] and not vote["strict_hybrid"]
    assert not vote["grouped"]
    assert not any(Y.assess(plan, depth, None, "prior_hold")["withdraw"].values())
    assert not any(
        Y.assess(plan, depth, Change(), "small_correction")["withdraw"].values()
    )
