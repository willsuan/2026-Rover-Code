"""Score common pixels, exercise numerical export and test held-camera isolation."""

from pathlib import Path

import numpy as np
import pytest
import torch

from rover_replay.records import canonical
from stereo_quality.data import Images
from . import collect, evaluate, filter, memory, rays, render, train
from .test_geometry import plane


def models():
    rng = np.random.default_rng(51)
    result = {}
    for kind in filter.KINDS:
        params = {
            k: rng.normal(0, 0.02, size=shape).astype(np.float32)
            for k, shape in filter.shapes(kind).items()
        }
        params["spread"].fill(1)
        result[kind] = filter.Model(kind, params)
    return result


def test_numeric_kernel_export():
    rng = np.random.default_rng(35)
    x = rng.normal(size=(64, len(rays.INPUT))).astype(np.float32)
    x[:, 0] += 100
    for kind in ("patch", "temporal"):
        net = train.Kernel(kind, train.normalize(x[:, : filter.dimensions(kind)]))
        with torch.no_grad():
            value, scale = net(torch.from_numpy(x))
        p = net.export().predict(x)
        np.testing.assert_allclose(value.numpy(), p.intensity, atol=2e-5)
        np.testing.assert_allclose(scale.exp().numpy(), p.scale, atol=2e-5)
    fitted = train.linear(x, x[:, 0] + 2)
    np.testing.assert_allclose(fitted.predict(x).intensity, x[:, 0] + 2, atol=1e-4)


def test_changed_model_schema_and_parameters(tmp_path: Path):
    info = dict(
        version=1,
        columns=list(rays.INPUT),
        models={k: m.export() for k, m in models().items()},
    )
    path = tmp_path / "filters.json"
    path.write_bytes(canonical(info))
    assert set(filter.load(path)[0]) == set(filter.KINDS)
    info["models"]["linear"]["weights"]["spread"][0] = 0
    path.write_bytes(canonical(info))
    with pytest.raises(ValueError, match="parameters"):
        filter.load(path)
    info["columns"] = list(reversed(rays.INPUT))
    path.write_bytes(canonical(info))
    with pytest.raises(ValueError, match="schema"):
        filter.load(path)


def test_target_hidden_until_after_render():
    before, current = plane(), plane(3)
    changed = Images(current.camera, current.left.copy(), np.zeros_like(current.right))
    history = memory.update(before, None)
    package = models()
    a = render.form(history, current.left, package)
    b = render.form(history, changed.left, package)
    assert set(a.images) == set(render.METHODS)
    for k in render.METHODS:
        np.testing.assert_array_equal(a.images[k], b.images[k])
    assert np.all(a.images["temporal"][~a.seen] == before.right[~a.seen])
    assert np.all(a.scale["temporal"][~a.seen] == 0)
    x = evaluate.scores(a, current.right)
    y = evaluate.scores(b, changed.right)
    assert x["all"]["temporal"] < y["all"]["temporal"]
    assert 0 < x["intersection"] <= x["coverage"] < 1
    lost = evaluate.refusal(history, current.left, current.right)
    assert lost["coverage"] == 0
    assert lost["all"]["temporal"] == lost["all"]["carry"]
    rows = [
        dict(index=1, status="start"),
        dict(index=2, status="ok", **x),
        dict(index=3, status="lost", **lost),
        dict(index=4, status="gap"),
    ]
    report = evaluate.summarize(rows)
    assert report["trials"] == 2 and report["visible_trials"] == 1
    assert report["comparisons"]["carry"]["ties"] == 1
    assert report["coverage"] == x["coverage"] / 2


def test_development_partition_and_ranking():
    assert collect.selected("fit", 48359)
    assert not collect.selected("fit", 48360)
    assert not collect.selected("fit", 48467)
    assert collect.selected("fit", 48468)
    with pytest.raises(ValueError):
        collect.selected("held", 48100)
    error = np.arange(10)
    assert evaluate.rank_error(error, error) == 3
    assert evaluate.rank_error(error, -error) == 6
    assert evaluate.bootstrap(np.ones(101)) == [1, 1]
