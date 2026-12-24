"""Static alignment limits, symmetric projection and invisible mounting changes."""

from dataclasses import replace
import cv2
import numpy as np
import pytest
from stereo_quality.data import Images
from . import rig_check as C, rig_run as R


def test_only_supplied_gravity_changes_nominal_plane():
    a = C.nominal(np.array([0.0, 0.0, 1.0]))
    b = C.nominal(np.array([0.0, 0.0, 0.90]))
    assert np.array_equal(a, b)
    assert abs(np.linalg.norm(a) - 109 * 0.12 / 0.758) < 1e-10
    assert a[0] == 0.0 and a[1] > 0 and a[2] > 0
    with pytest.raises(ValueError):
        C.nominal(np.array([0.0, 0.0, -1.0]))


def test_midpoint_equation_and_all_four_derivatives():
    q = np.array([0.175, 14.0, 8.0, 0.17, 1.0, 0.0])
    u, v, _, _ = C.grid()
    f = C.profile.load()[1].calibration
    d, J, shift = C.warp(q)
    x = (u + d * 0.5 - f.cx_px) / f.f_px
    y = (v - q[3] * 0.5 - f.cy_px) / f.f_px
    assert np.max(np.abs(d - (q[0] * x + q[1] * y + q[2]))) < 2e-12
    for i in range(4):
        step = np.eye(6)[i] * 1e-5
        finite = (C.warp(q + step)[0] - C.warp(q - step)[0]) / (2e-5)
        assert np.max(abs(finite - (J[:, i] if i < 3 else shift))) < 1e-8


@pytest.mark.parametrize("method", C.METHODS)
def test_unknown_stays_unknown(method):
    c = C.profile.load()[1].calibration
    blank = np.full(c.shape, 100, "u1")
    pair = Images(c, blank, blank)
    result = C.observe(pair, np.array([0.0, 0.0, 1.0]), method)
    assert result.plane is None and result.score_px is None and result.reason
    assert result.classify(4.0) == "unknown"
    for limit in (False, -1.0, 0.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            result.classify(limit)
    with pytest.raises(ValueError):
        C.observe(
            replace(pair, camera=replace(c, baseline_m=0.10)),
            np.array([0.0, 0.0, 1.0]),
            method,
        )


def test_tiled_reduces_curb_leverage():
    groups = C.grid()[-1]
    ok = np.ones(len(groups))
    g = 2 * ok
    diff = np.where(groups == 7, 2.0, 0.0)
    new = C.reweight(ok, diff, g, 3.0)
    assert (new[groups == 7] < 0.07).all()
    assert (new[groups != 7] == 1.0).all()


def test_one_observation_per_scene():
    def row(a, b):
        def view(x):
            return dict(measurements={k: dict(score_px=x) for k in C.METHODS})

        return dict(conditions={"gravel/normal": view(a), "bands/normal": view(b)})

    records = [row(1.0, 2.0) for _ in range(38)]
    with pytest.raises(ValueError):
        R.limits(records + [row(90.0, None)])
    cal = R.limits(records + [row(3.0, 0.1), row(None, 90.0)])
    assert all(x == dict(n=39, rank=39, limit_px=3.0) for x in cal.values())


def test_observer_unaware_of_truth_and_pairing():
    cv2.setNumThreads(1)
    example = R.sample(738, False)
    data = example["conditions"]
    assert len(data) == 19
    assert data["gravel/normal"]["source"] != data["bands/normal"]["source"]
    xs = [x["measurements"]["tiled"]["expected"] for x in data.values()]
    assert all(v == xs[0] for v in xs)
    a = data["gravel/normal"]
    assert a["truth"] == data["gravel/vertical"]["truth"]
    # A horizontal shift is in the pitched body frame. It changes effective
    # height slightly but preserves the direction of the optical plane normal.
    b = data["gravel/horizontal"]
    unit_a = np.asarray(a["truth"]) / np.linalg.norm(a["truth"])
    unit_b = np.asarray(b["truth"]) / np.linalg.norm(b["truth"])
    assert np.allclose(unit_a, unit_b, rtol=0, atol=1e-14)
    assert C.rms(np.subtract(a["truth"], b["truth"])) < 0.025
    for k in ("pitch", "raised"):
        assert a["truth"] != data["gravel/" + k]["truth"]
    cut = {k: dict(limit_px=0.24) for k in C.METHODS}
    table = R.summary([example], cut)
    for records in table["cases"].values():
        for v in records.values():
            assert v["consistent"] + v["warning"] + v["unknown"] == 1
    del data["gravel/pitch"]
    with pytest.raises(ValueError):
        R.summary([example], cut)
