"""Fixtures for purely visual fallback, calibration and donor selection."""

from dataclasses import replace

import numpy as np
import pytest

from .. import memory, geometry as g, rays
from ..test_geometry import CAMERA, full, plane
from . import KINDS, bank, mixture


def test_disparity_extension_leaves_measurements_alone():
    pair = plane()
    history = memory.update(pair, None)
    current = plane(2)
    step = memory.predict(history, current.left)
    raw = step.right_prior
    d = raw.d.copy()
    w = raw.weight.copy()
    sites = bank.describe(pair, current.left, step)
    supported = rays.describe(pair, current.left, raw, step.pose.current_from_previous)
    assert not np.intersect1d(sites.indices, supported.indices).size
    assert len(sites.indices) + len(supported.indices) == pair.left.size
    np.testing.assert_array_equal(d, raw.d)
    np.testing.assert_array_equal(w, raw.weight)
    np.testing.assert_array_equal(sites.border, raw.valid.ravel()[sites.indices])
    np.testing.assert_array_equal(sites.data[:, 0], pair.right.ravel()[sites.indices])
    assert sites.data.shape == (len(sites.indices), len(bank.COLUMNS))
    assert np.all(np.isfinite(sites.data))
    sampled = bank.describe(
        pair, current.left, step, rng=np.random.default_rng(4), limit=700
    )
    np.testing.assert_array_equal(
        sampled.data, sites.data[np.searchsorted(sites.indices, sampled.indices)]
    )


def test_empty_and_front_back_layers():
    history = memory.update(plane(), None)
    step = memory.predict(history, plane(1).left)
    empty = full(12)
    empty.d[:] = empty.weight[:] = 0
    filled = bank.describe(
        history.pair, plane(1).left, replace(step, right_prior=empty)
    )
    assert len(filled.indices) == CAMERA.width * CAMERA.height
    assert not filled.border.any()
    assert not filled.data[:, bank.N + 2 : bank.N + 10].any()
    np.testing.assert_allclose(
        bank.controls(filled.data)["previous"], bank.controls(filled.data)["rotation"]
    )
    d = empty.d.copy()
    d[55, 79] = 10
    d[55, 83] = 20
    sources = g.Depth(d, (d > 0).astype(np.float32))
    ids = np.array([55 * CAMERA.width + 80])
    near, mass, gap, minimum, maximum = bank.extend(sources, ids)
    assert [near.item(), mass.item(), gap.item(), minimum.item(), maximum.item()] == [
        10,
        1,
        1,
        10,
        20,
    ]


def test_robust_tensor_export_and_invalid_candidates(monkeypatch):
    paired = plane()
    current = plane(3)
    initial = memory.update(paired, None)
    step = memory.predict(initial, current.left)
    sites = bank.describe(paired, current.left, step)
    target = current.right.ravel()[sites.indices].astype(np.float32)
    x = sites.data
    monkeypatch.setattr(mixture, "EPOCHS", 2)
    for kind in KINDS:
        model, trace = mixture.fit(
            kind, (x[:500], target[:500]), (x[500:], target[500:])
        )
        assert len(trace) == 2
        other = mixture.Model(
            kind, {k: np.array(v, np.float32) for k, v in model.export().items()}
        )
        np.testing.assert_array_equal(
            model.predict(x).intensity, other.predict(x).intensity
        )
        broken = x.copy()
        broken[:, bank.N] = 0
        with pytest.raises(ValueError, match="donor"):
            other.predict(broken)
    # A high global logit cannot select a masked candidate.
    const = np.zeros(mixture.OUTPUTS, np.float32)
    const[3] = 10
    inp = np.zeros((3, len(bank.COLUMNS)), np.float32)
    inp[:, 0] = 41
    inp[:, 3] = 242
    inp[:, bank.N] = 1
    assert np.all(
        mixture.Model("global", dict(logits=const)).predict(inp).intensity == 41
    )


def test_large_sparse_lookup_matches_grid():
    x, y = g.grid(CAMERA)
    x = np.tile(x.ravel(), 4)
    y = np.tile(y.ravel(), 4)
    image = plane().left.astype(np.float32)
    np.testing.assert_array_equal(bank.gather(image, x, y), np.tile(image.ravel(), 4))


def test_primary_evaluation_blocks_exclude_every_seen_clip_and_buffer():
    from stereo_odometry.window.source import resolve
    from . import compare

    route = resolve(8)
    first = route.first
    prior = np.rint(np.linspace(first, route.last - 15, 12)).astype(int)
    forbidden = {i for index in prior for i in range(index - 16, index + 32)}
    blocks = compare.windows(route)
    assert len(blocks) == 11
    chosen = {i for a, b in blocks for i in range(a, b + 1)}
    assert chosen == set(range(first, route.last + 1)) - forbidden
    assert len(chosen) == 1175
    with pytest.raises(ValueError, match="section"):
        compare.windows(resolve(21))


def test_completing_an_image_never_edits_supported_geometry_or_exposes_target():
    from stereo_quality.data import Images
    from ..test_filter import models
    from ..cpu.predict import Reference
    from . import compare, engine

    base = Reference(models()["temporal"])
    dummy = mixture.Model("global", dict(logits=np.zeros(mixture.OUTPUTS, np.float32)))
    package = dict.fromkeys(KINDS, dummy)
    first, current = plane(), plane(2)
    previous = memory.update(first, None)
    changed = Images(CAMERA, current.left, np.zeros_like(current.right))
    a = engine.forecast(base, package, previous, current.left)
    b = engine.forecast(base, package, previous, changed.left)
    covered = a.base.scale > 0
    np.testing.assert_array_equal(a.image, b.image)
    np.testing.assert_array_equal(a.image[covered], a.base.image[covered])
    np.testing.assert_array_equal(a.base.step.right_prior.d, b.base.step.right_prior.d)
    yes = compare.scores(a, current.right)
    no = compare.scores(b, changed.right)
    assert yes["all"]["adaptive"] < no["all"]["adaptive"]
    assert yes["coverage"] == no["coverage"] == covered.mean()
    compare.check_base(
        dict(index=1, stamp_us=4, status="ok", **yes),
        dict(
            index=1,
            stamp_us=4,
            status="ok",
            coverage=yes["coverage"],
            inliers=yes["inliers"],
            all=dict(temporal=yes["all"]["carry"]),
        ),
        False,
    )
    with pytest.raises(ValueError, match="primary result"):
        compare.check_base(
            dict(index=1, stamp_us=4, status="ok", **yes),
            dict(
                index=1,
                stamp_us=4,
                status="ok",
                coverage=0,
                inliers=yes["inliers"],
                all=dict(temporal=0),
            ),
            False,
        )

    blank = Images(CAMERA, np.zeros_like(current.left), current.right)
    source = [
        (0, 0, first),
        (1, 10, current),
        (2, 20, blank),
        (3, 30, changed),
        (4, 40, first),
        (5, 50, current),
    ]
    rows, timing = compare.replay(source, [(0, 2), (4, 5)], base, package)
    assert [r["status"] for r in rows] == ["start", "ok", "lost", "start", "ok"]
    assert len(timing) == 2
    assert rows[2]["all"]["adaptive"] == rows[2]["all"]["carry"]
    summary = compare.summarize(rows)
    assert summary["attempts"] == 3 and summary["refused"] == 1
    assert len(summary["blocks"]) == 2
    assert not compare.decision({8: summary, 20: summary, 12: summary})[
        "prefer_adaptive"
    ]


def test_appearance_decision_requires_every_control_and_both_rechecks():
    from copy import deepcopy
    from . import METHODS, compare

    whole = dict.fromkeys(METHODS, 4.0)
    whole["adaptive"] = 2.0
    row = {
        "all": whole,
        "missing": whole.copy(),
        "blocks": [None] * 11,
        "comparisons": {name: {"block_wins": 6} for name in METHODS[:-1]},
    }
    passing = {section: deepcopy(row) for section in (8, 20, 12)}
    assert compare.decision(passing)["prefer_adaptive"]
    for method in METHODS[:-1]:
        for metric in ("all", "missing"):
            changed = deepcopy(passing)
            changed[8][metric][method] = 2.0
            assert not compare.decision(changed)["prefer_adaptive"]
        changed = deepcopy(passing)
        changed[8]["comparisons"][method]["block_wins"] = 5
        assert not compare.decision(changed)["prefer_adaptive"]
    for n in (20, 12):
        changed = deepcopy(passing)
        changed[n]["all"]["carry"] = 2.0
        assert not compare.decision(changed)["prefer_adaptive"]
    with pytest.raises(ValueError, match="missing completion route"):
        compare.decision({8: row})


def test_previous_and_current_fallback_order():
    # Validity bits, independently of brightness, determine fixed controls.
    x = np.zeros((4, len(bank.COLUMNS)), np.float32)
    x[:, :4] = [122, 99, 63, 5]
    for i in range(4):
        x[i, bank.N : bank.N + i + 1] = 1
    actual = bank.controls(x)
    np.testing.assert_array_equal(actual["carry"], [122, 122, 122, 122])
    np.testing.assert_array_equal(actual["rotation"], [122, 99, 99, 99])
    np.testing.assert_array_equal(actual["previous"], [122, 99, 63, 63])
    np.testing.assert_array_equal(actual["current"], [122, 99, 63, 5])


def test_numeric_probe_keeps_refusals_separate_from_losses():
    from . import probe

    rows = [
        dict(index=10, block=0, status="start"),
        dict(index=11, block=0, status="lost", reason="none", all={"carry": 17}),
    ]
    for index, score in enumerate([1.5, 1, 0.7, 3], 12):
        methods = dict(carry=1, adaptive=score)
        rows.append(
            dict(
                index=index,
                block=0,
                status="ok",
                all=methods,
                missing=methods,
                inliers=46,
                coverage=0.8,
            )
        )
    report = probe.inspect(rows)
    assert report["adaptive_wins"] == report["refused"] == 1
    assert report["adaptive_losses"] == 2
    assert [item["index"] for item in report["examples"]] == [15, 12]
    assert probe.inspect(rows, index=11)["examples"][0]["reason"] == "none"
    with pytest.raises(ValueError, match="outside"):
        probe.inspect(rows, index=7)
