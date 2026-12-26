"""Stationary, ambiguous and broken sensor histories are different outcomes."""

from dataclasses import replace
import numpy as np
import torch
import pytest

from .. import corpus
from . import detector, features, histories, motion, train


def pattern(n=4):
    rng = np.random.default_rng(9293)
    im = rng.integers(40, 201, (60, 96, 3), dtype="u1")
    return np.stack([im] * n)


def stationary():
    return pattern(), np.zeros(20, "f"), np.zeros((20, 6), "f")


def test_pixel_centres_rotation_direction_and_calibration():
    G = motion.projection()
    centre = np.flatnonzero((G.motions == 0).all(1)).item()
    expected = np.column_stack([G.column, G.row])
    np.testing.assert_allclose(G.warp[centre], expected, atol=1e-5)
    # A positive left turn brings the world to the right in the new image.
    # Looking backward, therefore, samples the previous image to the left.
    assert np.all(G.warp[centre + 1, :, 0] < G.column)
    assert (G.warp >= 0).all() and (G.warp < [95, 59]).all()
    assert all(not a.flags.writeable for a in vars(G).values())
    z, ok = motion.surface(pattern())
    assert ok and np.all(z.argmax(-1) == centre)
    np.testing.assert_allclose(z[:, centre], 1.0, atol=2e-5)


def test_rate_grid_excludes_unobserved_initial_interval():
    _, g, e = stationary()
    g[4:] = 0.12
    e[4:] = 0.5
    g[:4] = 7
    e[:4] = -18
    q = motion.increments(g, e)
    np.testing.assert_allclose(q, [[0.035, 0.06]] * 3)
    np.testing.assert_allclose(motion.increments(g), [[0, 0.06]] * 3)
    g.fill(0)
    increments = motion.increments(g, e)
    assert not motion.informative(increments, False)
    assert motion.informative(increments, True)
    for x in (None, np.full(20, np.nan), g[:10], np.full(20, 9.1)):
        with pytest.raises(ValueError):
            motion.increments(x)
    with pytest.raises(ValueError):
        motion.increments(g, e[:, :3])


def test_different_peaks_for_the_same_picture_are_not_independent():
    width = len(motion.projection().motions)
    z = np.zeros((2, 3, width), "f")
    z[:, :, 0] = 0.8
    z[0, :, width // 2] = 0.799
    x = features.compare(z, np.zeros((2, 3, 2), "f"), wheels=True)
    result = features.simple(x)
    assert result["peak"][0] == result["peak"][1]
    assert result["gap"][0] < 0.002 and result["gap"][1] > 0.7


def test_an_unknown_wheel_is_not_a_stationary_wheel():
    rng = np.random.default_rng(1)
    z = rng.random((2, 3, 315), dtype="f")
    y = rng.normal(0, 0.04, (2, 3, 2)).astype("f")
    y[1, :, 1] = y[0, :, 1]
    z[1] = z[0]
    f = features.compare(z, y, wheels=False)
    np.testing.assert_array_equal(f[0], f[1])
    full = features.compare(z, y, wheels=True)
    assert not np.array_equal(full[0], full[1])


def test_low_motion_is_unresolved_and_masked_stays_ineligible():
    video, g, e = stationary()
    rule = dict(method="gap", wheels=True, level=detector.threshold(np.full(120, 0.08)))
    q = detector.inspect(video, g, encoder=e, record=rule)
    assert q.status == "unresolved" and q.strict and not q.veto
    fault = detector.inspect(video, g + 0.24, encoder=e, record=rule)
    assert fault.status == "conflict" and fault.veto
    for x in ("blank", "masked"):
        d = histories.change_video(video[None], x)[0]
        missing = detector.inspect(d, g, encoder=e, record=rule)
        assert missing.strict and missing.veto and missing.status == "unsupported"
    assert not motion.surface(np.full_like(video, 110))[1]
    with pytest.raises(ValueError):
        detector.inspect(video, g, record=rule)
    with pytest.raises(ValueError):
        motion.surface(video[1:])


def test_donors_and_no_leakage():
    n = 64
    data = histories.Blocks(
        np.zeros((n, 3, 315), "f"),
        np.ones(n, bool),
        np.zeros((n, 3, 2), "f"),
        "hash",
        "fit",
        "clean",
    )
    ids = np.arange(n)
    for k in ("wrong_view", "near_view"):
        j = data.donor(k)
        assert (j // 32 == ids // 32).all()
        assert (j != ids).all()
    np.testing.assert_array_equal(
        data.donor("wrong_view"), np.roll(ids.reshape(2, 32), 1, 1).ravel()
    )
    for invalid in (
        replace(data, part="test"),
        replace(data, change="gain"),
        replace(data, supported=np.zeros(n, bool)),
    ):
        with pytest.raises(ValueError):
            histories.matrix(invalid, True)
    with pytest.raises(ValueError):
        histories.load(None, "calibration", pilot=True)
    with pytest.raises(ValueError):
        histories.load(None, "fit", change="gyro_bias")


def test_portable_scores_have_no_batch_context():
    torch.manual_seed(9388)
    model = train.Alignment().eval()
    x = torch.randn(18, 3, detector.CHANNELS)
    learned = detector.decode(model.encode())
    y = detector.neural(x.numpy(), learned)
    ref = model(x).detach().numpy()
    np.testing.assert_allclose(y, ref, rtol=0, atol=2e-7)
    single = np.array([detector.neural(t.numpy()[None], learned)[0] for t in x])
    np.testing.assert_array_equal(y, single)
    for value in (
        np.zeros(1),
        np.full(detector.CHANNELS, np.nan),
        np.zeros(detector.CHANNELS, "f"),
    ):
        blob = corpus.encode(
            {
                **{k: t.detach().numpy() for k, t in model.state_dict().items()},
                "scale": value,
            }
        )
        with pytest.raises(ValueError):
            detector.decode(blob)


def test_contrastive_fit_uses_row_and_column_alignment():
    matrix = torch.eye(32)[None].repeat(2, 1, 1)
    good = 5.0 - 10.0 * matrix
    assert train.objective(good) < train.objective(good.roll(1, dims=2))
    order = torch.randperm(32)
    torch.testing.assert_close(
        train.objective(good[:, order][:, :, order]), train.objective(good)
    )
    with pytest.raises(ValueError):
        train.objective(good[:, :5])


def test_order_statistic_and_threshold_ties():
    for n, rank in ((99, 99), (128, 128), (3072, 3043)):
        values = np.arange(n, dtype=float)
        rule = detector.threshold(values)
        assert rule["rank"] == rank and rule["value"] == rank - 1
        reject = detector.alarm(values, np.ones(n, bool), rule)
        assert reject.sum() == n - rank
    with pytest.raises(ValueError):
        detector.threshold(np.ones(98))
    with pytest.raises(ValueError):
        detector.alarm(values, np.ones(n, bool), dict(rule, rank=1))
