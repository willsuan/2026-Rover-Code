from dataclasses import replace

import numpy as np
import pytest

from rover_dynamics.observations import History
from .dataset import construct
from .observer import Linear, Observer, export_linear
from .sensor import SHAPE
from .test_dataset import Motion, fixture


def context():
    class FixtureMotion(Motion):
        identity = "stub"

    m = FixtureMotion()
    h = History(np.zeros((1, 20, 2)), np.zeros((1, 20, 6)), np.zeros((1, 20)))
    plans = np.random.default_rng(4).uniform(-0.9, 0.9, (7, 20, 2)).astype("f4")
    return m, h, plans


@pytest.mark.parametrize("vision", [True, False])
def test_numerical_baseline_and_integrity(tmp_path, vision):
    m, h, plans = context()
    root = tmp_path / "ridge"
    fitted = export_linear(fixture(4), root, vision=vision)
    frame = np.zeros(SHAPE, np.uint16)
    observer = Observer.capture(m, h, frame)
    outlook = observer.forecast(plans, fitted)
    assert outlook.reason == "insufficient_ground"
    assert outlook.unsupported.all()
    assert outlook.tilt is None
    assert outlook.support.shape == (7, 20, 6)
    if vision:
        np.testing.assert_array_equal(outlook.path, outlook.prior)
    else:
        assert not np.array_equal(outlook.path, outlook.prior)
    with pytest.raises(ValueError):
        observer.forecast(plans, replace(fitted, base_model="changed"))
    with pytest.raises(ValueError):
        Linear.load(root, base_model="changed")
    raw = (root / "coefficients.npy").read_bytes()
    (root / "coefficients.npy").write_bytes(raw[:-1])
    with pytest.raises(ValueError):
        Linear.load(root, base_model="stub")


def test_batch_equivalence_and_reuse(tmp_path):
    from .preview import directions
    from .sensor import OFFSET, SCALE

    m, h, plans = context()
    fitted = export_linear(fixture(4), tmp_path / "model")
    disp = -(SCALE * directions()[..., 2]) / (OFFSET[2] + 0.4)
    frame = np.clip(np.rint(disp), 0, 65535).astype("<u2")
    session = Observer.capture(m, h, frame)
    assert not session.terrain.reason
    all_plans = session.forecast(plans, fitted)
    reference = construct(m, h, plans[None], frame[None, None])
    np.testing.assert_allclose(
        all_plans.path, fitted.rule.predict(reference), atol=1e-7
    )
    for i in range(len(plans)):
        single = session.forecast(plans[[i]], fitted)
        np.testing.assert_allclose(single.path, all_plans.path[[i]], atol=1e-7)
        np.testing.assert_array_equal(single.support, all_plans.support[[i]])
    for invalid in (
        plans[:, 1:],
        plans[:0],
        plans[:, :, :1],
        np.repeat(plans, 40, axis=0),
        plans * 3,
    ):
        with pytest.raises(ValueError):
            session.inputs(invalid)
    with pytest.raises(ValueError):
        Observer.capture(m, h.take([0, 0]), frame)
