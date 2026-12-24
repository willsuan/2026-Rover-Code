from types import SimpleNamespace

import numpy as np
import pytest

from .context import Context
from .dataset import SOURCES
from .kernel import Kernel
from .metrics import endpoint_errors
from .test_kinematics import fixture


def test_kernel_is_endpoint_only():
    d = fixture()
    train = d.take(slice(45))
    test = d.take(slice(45, None))
    kernel = Kernel.fit(Context.fit(train), train)
    pred = kernel.predict(test.query)
    assert pred.shape == test.target.shape
    # The fixture's pose dynamics and measured encoder response differ.
    # Verify the Matérn correction independently in its declared units.
    q = test.query
    ref = kernel.context
    x = np.r_[q.initial[0], q.commands[0].mean(0)] / ref.nominal.scale
    r = np.linalg.norm(kernel.inputs - x, axis=1) * np.sqrt(3) / 1.5
    delta = np.sum(((1 + r) * np.exp(-r))[:, None] * kernel.weights, axis=0)
    prior = (ref.nominal.predict(q)[0, -1] + ref.bounded.predict(q)[0, -1]) / 2
    np.testing.assert_allclose(pred[0], prior + delta, atol=1e-10)
    assert np.max(endpoint_errors(test, pred)[:, 0]) < 0.1
    with pytest.raises(ValueError):
        endpoint_errors(test, pred[:, :2])


def test_exclusion_precedes_any_adaptation():
    pytest.importorskip("torch")
    from .transfer import heldout_source, symmetric

    for target in SOURCES:
        m = SimpleNamespace(context={k: None for k in SOURCES if k != target})
        sibling = heldout_source(m, target)
        assert target != sibling and target.split("_")[0] == sibling.split("_")[0]
        m.context[target] = None
        with pytest.raises(ValueError, match="withheld"):
            heldout_source(m, target)

    d = fixture()
    mirrored = symmetric(d)
    n = len(d.row)
    assert np.allclose(mirrored.query.commands[n:, :, 0], d.query.commands[:, :, 1])
    assert np.allclose(mirrored.path[n:], d.path * [1, -1, -1])
