from copy import deepcopy
import cv2 as cv
import mujoco as mj
import numpy as np
import pytest
from rover_replay.records import canonical, parse
from . import trial as T, fit, check, score


@pytest.fixture(scope="module")
def inputs():
    cv.setNumThreads(1)
    return T.Inputs.load()


@pytest.fixture(scope="module")
def mixture(inputs):
    source, _ = T.T.evaluate(
        "matched", 3, inputs.readers, True, inputs.limits, inputs.empirical
    )
    return T.evaluate(source, "mixture_matched", inputs, True, collect=True)


def test_analytic_surface_is_independent_of_ray_api():
    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size="1 2 3"/></worldbody></mujoco>'
    )
    snapshot = mj.MjData(model)
    mj.mj_forward(model, snapshot)
    eye = np.array([0.0, 0.0, 5.0])
    directions = np.array(
        [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, -4.0]]
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    z = check.nearest_box(model, snapshot, eye, directions)
    assert z[0] == 2 and np.isinf(z[[1, 2]]).all()
    assert z[3] == pytest.approx(np.sqrt(17.0) / 2)
    scalar, _ = T.rays.cast(model, snapshot, eye, directions)
    assert np.allclose(np.where(scalar < 0, np.inf, scalar), z)
    with pytest.raises(ValueError, match="camera in box"):
        check.nearest_box(model, snapshot, np.zeros(3), directions)


def test_does_not_reuse_the_old_review_on_new_observations(inputs, mixture):
    row, payload = mixture
    old = row["original"]
    new = T.recover(row)
    assert old["plan"] == new["plan"] and "review" not in new
    assert (
        new["measurements"]["blind"]["truth"] == old["measurements"]["blind"]["truth"]
    )
    _, _, a, b = payload["blind"]
    assert T.sha(a) == old["measurements"]["blind"]["depth"]
    assert T.sha(b) == new["measurements"]["blind"]["depth"]
    T.vector(parse(canonical(row)), "mixture_matched", True, inputs)


def test_reject_changed_physical_receipt(inputs, mixture):
    changed = deepcopy(mixture[0]["original"])
    changed["measurements"]["blind"]["transfer"] = "0" * 64
    with pytest.raises(ValueError, match="physical outcome changed"):
        T.evaluate(changed, "mixture_matched", inputs, True)


def test_reject_changed_render(inputs, mixture):
    changed = deepcopy(mixture[0])
    changed["scalar"]["blind"]["depth"] = "0" * 64
    with pytest.raises(ValueError, match="incomplete scalar"):
        T.vector(changed, "mixture_matched", True, inputs)


def test_same_start_weights_for_single_or_dual_observations(mixture):
    read = T.recover(mixture[0])["measurements"]["blind"]
    assert read["view"]["status"] == "available"
    rows = [
        dict(measurements=dict(settled=read, pulse=read)),
        dict(measurements=dict(settled=read, pulse=None)),
    ]
    data = fit.fit(rows, "pilot", True)
    limits, bank = fit.model(data)
    assert limits["available"] == 2
    assert np.allclose(bank.mass, [0.25, 0.25, 0.5])
    data["samples"][0][-1] = 0.0
    with pytest.raises(ValueError, match="distribution"):
        fit.model(data)


def test_never_remove_holds_when_comparing_renderers(inputs):
    source, _ = T.O.evaluate("negative", 0, inputs.readers, True)
    row, _ = T.evaluate(source, "optical_negative", inputs, True)
    output = score.comparison([row], "settled", inputs, inputs.limits, inputs.empirical)
    for control in output["methods"].values():
        assert control["starts"] == 1
        assert control["transfer"]["holds"] == 1
        assert control["methods"]["jaw_interval"]["withheld"] == 1
    assert output["depth"]["pixels"] == 0


def test_scalar_reader_requires_synthetic_opt_in(mixture, tmp_path):
    from . import reader as R
    from optical_release.demo import capture

    row, payload = mixture
    data = T.recover(row)
    observed = data["measurements"]["blind"]
    goal = data["plan"]["marker_mm"]
    obs, eyes, _, z = payload["blind"]
    capture(tmp_path, "example", eyes, z, obs.timestamps(), observed["slides"], False)
    checked = R.review(tmp_path, goal, scalar=True)
    profile, bank = R.issued()
    expected = score.note(data, "blind", profile, bank)
    assert checked["optical"]["distance_mm"] == expected["distance_mm"]
    assert checked["optical"]["radius_mm"] == expected["radius_mm"]
    assert checked["empirical"]["position_score"] == expected["position_score"]
    assert checked["approval"] is False and checked["calibration"] == R.PROFILE
    assert R.review(tmp_path, goal)["empirical"] is None
    path = tmp_path / "capture.json"
    spec = parse(path.read_bytes())
    spec["source"] = "recorded"
    path.write_bytes(canonical(spec))
    recorded = R.review(tmp_path, goal, scalar=True)
    assert recorded["approval"] is False and recorded["calibration"] is None
    assert recorded["empirical"] is None and recorded["optical"]["radius_mm"] is None
