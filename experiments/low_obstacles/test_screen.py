"""Statistical choices, missing evidence and portable network behavior."""

import numpy as np
import pytest
from . import geometry as G, screen as S, evaluate as E, model as M, data as D


def dummy_net(mode="distance"):
    rng = np.random.default_rng(23)
    parameters = {k: rng.normal(0, 0.3, v).astype("f4") for k, v in M.arrays().items()}
    return M.Model(parameters, mode)


def raw(n=2):
    return np.random.default_rng(43).uniform(0, 1, (n, 2, 8, 32, 44)).astype("f4")


@pytest.mark.parametrize("mode", M.MODES)
def test_symmetries_and_batches(mode):
    x = raw(17)
    net = dummy_net(mode)
    y = net(x)
    assert y.shape == (17, 32, 44)
    np.testing.assert_array_equal(y, net(x[:, ::-1]))
    np.testing.assert_allclose(y[:1], net(x[:1]), atol=1e-5)
    assert np.isfinite(y).all()


def test_optional_distance():
    a = raw()
    assert np.any(dummy_net("local")(a) != dummy_net("distance")(a))
    assert not M.context("local").any()
    assert np.array_equal(M.context("distance"), M.context("distance")[::-1])
    with pytest.raises(ValueError):
        M.context("label")


@pytest.mark.parametrize("bad", (np.nan, float("inf"), -1, 10))
def test_bad_statistics(bad):
    x = raw()
    x[0, 1, 4, 13, 4] = bad
    with pytest.raises(ValueError):
        dummy_net()(x)


def test_wrong_shape_and_weights():
    net = dummy_net()
    with pytest.raises(ValueError):
        net(raw()[:, :1])
    with pytest.raises(ValueError):
        net(raw(0))
    with pytest.raises(ValueError):
        M.Model({}, net.mode)
    with pytest.raises(ValueError):
        M.Model({**net.weights, "spatial.bias": np.full(12, np.nan, "f4")}, net.mode)


def test_scene_order_statistic():
    assert S.limit([]) is None and S.limit(range(18)) is None
    assert S.limit(range(19)) == 18.0
    assert S.limit(range(39)) == 37.0
    assert S.limit(range(384)) == 365.0
    assert S.limit([0.6] * 21) == 0.6
    with pytest.raises(ValueError):
        S.limit([np.nan])
    with pytest.raises(ValueError):
        S.limit(np.zeros((10, 9)))


def test_grouping_before_calibration():
    ok = np.ones((21, 2, 9), bool)
    ok[-1] = False
    ok[0, 0, 0] = False
    x = np.zeros(ok.shape)
    x[-1] = 900.0
    x[0, 0, 0] = 300.0
    x[1, 1, 8] = 2.0
    n, cuts = E.cuts(E.Probes(ok, dict(height=x, cnn=x * 2), {}))
    assert n == 20 and cuts == dict(height=2.0, cnn=4.0)


def test_score_paths_and_out_of_view():
    f = G.Basis(0.5, 0.083, 0.0)
    x = raw(1)[0]
    x[:, 0] = 1
    z = np.where(G.X > 0, 2.0, -1.0)
    evidence = S.Evidence(f, x, z)
    assert evidence.measure(f).cnn == 2.0
    assert evidence.measure(G.Basis(0.465, 0.083, 0.0)).cnn == -1.0
    with pytest.raises(ValueError, match="outside"):
        evidence.measure(G.Basis(0.6, 0.083, 0.0))
    with pytest.raises(ValueError, match="non-finite"):
        evidence.measure(G.Basis(0.5, 0.083, np.nan))


def test_vetoes_fail_closed_and_allow_ties():
    net = dummy_net()
    rule = S.Rule(net, 5.0, 1.0)
    for tag in S.METHODS:
        assert rule.status(tag, None) == "unsupported"
        assert rule.status(tag, S.Scores(5.0, 1.0)) == "retained"
        assert S.Rule(net, None, None).status(tag, S.Scores(1.0, 1.0)) == "uncalibrated"
    q = S.Scores(4.0, 1.1)
    assert rule.status("height", q) == "retained"
    assert rule.status("cnn", q) == rule.status("combined", q) == "veto"
    with pytest.raises(ValueError):
        rule.status("unknown", q)
    with pytest.raises(ValueError):
        S.Scores(np.nan, 1.0)
    with pytest.raises(ValueError):
        S.Rule(net, 5.0, float("inf"))


def test_paired_contrast_resamples_clusters():
    x = np.zeros((2, 2, 9), bool)
    target = np.ones_like(x)
    target[0] = False
    target[0, 0, 0] = True
    z = x.copy()
    z[0] = True
    quoted = E.contrast(x, z, target)
    assert quoted["rate_difference"] == 1 / 19
    assert quoted["valid_draws"] == E.SAMPLES and quoted["interval95"] == [0.0, 1.0]
    assert E.contrast(x, z, x) is None


def test_unknowns_not_counted_as_success():
    x = np.ones((2, 2, 9), bool)
    ok = x.copy()
    ok[1, 1] = False
    ok[0, 1, 0] = False
    original = x.copy()
    original[1, 1] = False
    scores = np.stack([original, x], -1).astype("f4")
    outcomes = x.copy()
    outcomes[0] = False
    d = D.Dataset(
        {},
        (),
        (),
        dict(valid=np.array([[1, 1], [1, 0]]), scores=scores, conflict=outcomes),
    )
    p = E.Probes(ok, dict(height=x * 1.0, cnn=x * 0.0), {})
    active = E.decisions(p, S.Rule(dummy_net(), 0.1, 0.1))
    report = E.summarize(d, p, active, slice(None))
    assert report["unsupported"] == 10 and report["unsupported_parent_clear"] == 1
    assert report["matched_missed"] == 9 and report["matched_clear"] == 17
    assert report["methods"]["height"]["false_veto"] == 17
    assert report["methods"]["cnn"]["missed"] == 9
    assert not E.decisions(p, S.Rule(dummy_net(), None, None))


def test_same_convolution_as_trainer():
    torch = pytest.importorskip("torch")
    from .train import Net

    torch.set_num_threads(1)
    torch.manual_seed(162)
    x = raw()
    x[:, :, 0] *= 7.0
    for mode in M.MODES:
        net = Net(mode)
        native = net(torch.from_numpy(M.prepare(x))).detach().numpy()
        np.testing.assert_allclose(net.export()(x), native, rtol=3e-5, atol=8e-5)
