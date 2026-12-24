"""Differential tests for numerical export, masked observations and paired timings."""

import numpy as np
import pytest
from . import export, model, parity, project, runtime, timing
from .test_projection import planar
from .test_survey import checkpoint


@pytest.mark.parametrize("arm", project.KINDS)
def test_model_matches_opencv(tmp_path, arm):
    pytest.importorskip("onnx")
    checkpoint(tmp_path, arm)
    net = model.Model.load(tmp_path)
    blob = export.graph(net)
    assert blob == export.graph(net)
    engine = runtime.Graph(net, blob)
    rng = np.random.default_rng(51)
    pa = project.patch(planar((0.04, 0.03, -0.43), 0.0))
    pa.channels[:] = rng.normal(0, 0.25, pa.channels.shape)
    for p in (pa, project.patch(np.zeros(project.S.SHAPE, "u2"))):
        reference = net.predict(p)
        result = engine.predict(p)
        np.testing.assert_allclose(reference.risk, result.risk, rtol=1e-5, atol=2e-6)
        np.testing.assert_allclose(
            reference.height, result.height, rtol=1e-5, atol=2e-6
        )
        np.testing.assert_array_equal(reference.raised, result.raised)


def test_native_and_support():
    pytest.importorskip("_survey_native")
    native = runtime.Native()
    rng = np.random.default_rng(836)
    image = planar((-0.03, 0.04, -0.48), 0)
    for x in (image, np.zeros_like(image)):
        for _ in range(4):
            x[rng.random(x.shape) < 0.25] = 0
            ref = project.patch(x)
            measured = native.patch(x, False)
            p = native.patch(x)
            assert parity.patch_check({}, ref, p) == 0
            np.testing.assert_array_equal(
                measured.channels, project.ablate(p.channels, "measured")
            )
    for bad in (
        image[:, ::-1],
        image.astype("i4"),
        image.reshape(-1),
        np.ndarray(
            image.shape, dtype="u2", buffer=bytearray(image.nbytes + 1), offset=1
        ),
    ):
        with pytest.raises(ValueError):
            native.patch(bad)


def test_timing_checks_complete_order():
    a = np.zeros(project.S.SHAPE, "u2")
    methods = {
        k: lambda image: (image == 0, image != 0) for k in ("single", "single_native")
    }
    rows = timing.run(methods, [a, a])
    assert timing.summarize(rows, methods, 2)["single_native"]["changed"] == 0
    rows[1]["order"].reverse()
    with pytest.raises(ValueError):
        timing.summarize(rows, methods, 2)
    rows[1]["order"].reverse()
    rows[0]["ns"]["single"] = 0
    with pytest.raises(ValueError):
        timing.summarize(rows, methods, 2)


def test_parity_diagnostics():
    a = np.zeros((3, 5), bool)
    b = a.copy()
    a[0, 0] = True
    b[1, :2] = True
    doc = {}
    parity.diagnostic(doc, "net", 0, a, a)
    parity.diagnostic(doc, "net", 1, a, b)
    assert doc["net"] == dict(changed_images=1, added=1, removed=2, indices=[1])
    with pytest.raises(ValueError):
        parity.maxima({}, "plane", [0], [1], 1e-8)
