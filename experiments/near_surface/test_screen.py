"""Review the color control, calibration and reconstruction without trained files."""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from low_obstacles.test_screen import dummy_net
from . import screen as S, measure as M, model, data as D, evaluate as E


def readers():
    return {k: model.Reader(k, dummy_net(), "sample") for k in model.VARIANTS}


def sample():
    return np.random.default_rng(71).uniform(0, 1, (2, *M.LAYOUT)).astype("<f2")


def test_ablation_removes_only_color_and_preserves_input():
    x = sample()
    y = x.copy()
    a, b = model.features(x, "range"), model.features(x, "color")
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(b, x)
    np.testing.assert_array_equal(a[:, :, :6], b[:, :, :6])
    assert not a[:, :, 6:].any() and b[:, :, 6:].any()
    y[:, :, 6:] = 0.0
    nets = readers()
    assert np.array_equal(nets["range"](x), nets["range"](y))
    assert not np.array_equal(nets["color"](x), nets["color"](y))
    for k, net in nets.items():
        np.testing.assert_array_equal(net(x), net(x[:, ::-1]))
    with pytest.raises(ValueError):
        model.features(x, "labels")
    with pytest.raises(ValueError):
        model.features(x.astype(float), "range")


@pytest.mark.parametrize(
    "fault", ["nan", "missing", "type", "field", "unmatched", "shape"]
)
def test_bad_calibration_or_feature_does_not_mean_clear(fault):
    nets = readers()
    thresholds = dict.fromkeys(S.METHODS, 1.0)
    x = sample()[0]
    if fault == "missing":
        del thresholds["temporal"]
    elif fault == "nan":
        thresholds["color"] = float("nan")
    elif fault == "type":
        thresholds["range"] = True
    elif fault == "field":
        x[1, 2, 0, 1] = np.nan
    elif fault == "unmatched":
        nets["range"] = nets["color"]
    else:
        x = x[:, :, :-1]
    with pytest.raises(ValueError):
        S.detect(S.maps(nets, x), thresholds)


def test_only_evidence_above_cutoff_contributes():
    basis = M.G.Basis(0.5, 0.083, 0.37)
    maps = {k: np.ones(M.REGION.shape) for k in S.METHODS}
    maps["range"][~M.REGION] = 3.0
    cut = dict.fromkeys(S.METHODS, 1.0)
    x, y = np.argwhere(M.G.mask(basis, basis) & M.REGION)[3]
    maps["range"][x, y] = 1.01
    seen = S.Observation(basis, S.detect(maps, cut))
    assert seen.veto("range", basis)
    assert not seen.veto("color", basis)
    assert seen.obstacles("temporal").shape == (0, 2)
    np.testing.assert_allclose(
        seen.obstacles("range"), [basis.table(M.G.X[x, y], M.G.Y[x, y])]
    )
    with pytest.raises(ValueError):
        seen.veto("range", M.G.Basis(1.0, 1.0, 0.37))
    with pytest.raises(ValueError):
        replace(seen, active={"range": M.REGION})


def test_matched_color_intervention_must_have_identical_range_evidence():
    def one(k):
        item = D.A.fixture(k, 0, True)[0]
        r, x = D.A.collect(k, 0, True)
        return D.Dataset(
            {k: k},
            (item,),
            (r["original"],),
            (r,),
            {key: value[None] for key, value in x.items()},
        )

    x, y = one("small"), one("pattern")
    D.paired(x, y)
    y.arrays["inputs"][..., 0, 2, 0, 1] = 100
    with pytest.raises(ValueError):
        D.paired(x, y)
    with pytest.raises(ValueError):
        D.separate(x, y)
    with pytest.raises(ValueError):
        D.load(None, ("fit0", "test"), True)


def test_no_credit_for_previous_veto_or_unsupported_probes():
    x = dict(
        valid=np.array([[1, 0]], "u1"),
        scores=np.array(
            [[[[1, 1], [1, 2], [1, 3], [1, -1000], [0, 0]], [[0, 0]] * 5]], "f4"
        ),
        conflict=np.array([[[1, 0, 1, 1, 1], [0] * 5]], "u1"),
    )
    old = SimpleNamespace(height=2.0)
    veto = {k: np.zeros_like(x["conflict"], bool) for k in S.METHODS}
    veto["range"][0, 0] = True
    totals = E.summary(SimpleNamespace(arrays=x), old, veto, slice(None), True)
    assert (
        totals["parent_clear"] == 4
        and totals["supported"] == 3
        and totals["remaining"] == 2
    )
    assert (
        totals["held_by_height"] == 1
        and totals["overlap"] == 1
        and totals["registered"] == 1
    )
    assert (
        totals["methods"]["range"]["missed"] == 0
        and totals["methods"]["range"]["incorrect"] == 1
    )
    assert (
        totals["effects"]["range_minus_temporal"]["missed"]["rate_difference"] == -1.0
    )
    assert (
        totals["effects"]["range_minus_temporal"]["incorrect"]["rate_difference"] == 1.0
    )


def test_training_and_portable_projection_agree():
    torch = pytest.importorskip("torch")
    from low_obstacles import train

    torch.set_num_threads(1)
    torch.manual_seed(99)
    net = train.Net("distance").eval()
    x = sample()
    for k in model.VARIANTS:
        y = model.features(x, k)
        with torch.no_grad():
            prediction = net(torch.from_numpy(y)).numpy()
        out = model.Reader(k, net.export(), "debug")(x)
        np.testing.assert_allclose(prediction, out, atol=2.0e-5, rtol=2.0e-5)
