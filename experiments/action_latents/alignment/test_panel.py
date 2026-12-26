"""Block-preserving substitutions, impossible controls and independent veto counts."""

from __future__ import annotations
import numpy as np
import pytest
from . import archive, assess, panel, surface, study


def trained():
    rng = np.random.default_rng(55217)
    rec = {
        k: rng.normal(0, 0.1, size=shape).astype("f")
        for k, shape in archive.SHAPES.items()
    }
    rec["scale"][:] = 1
    return {name: rec for name in archive.NAMES}


def cases():
    rng = np.random.default_rng(6119)
    rgb = rng.integers(0, 245, size=(32, 60, 96, 3), dtype="u1")
    plane = np.rint(6 + 4.36 * np.arange(120)).astype(np.uint16)
    depth = np.broadcast_to(plane[None, :, None], (32, 120, 192)).copy()
    depth[:16, 40:66, 78:96] += 72
    return rgb, depth


def test_donors():
    rgb, depth = cases()
    pair = panel.nearest(surface.soften(surface.project(depth)))
    assert np.all(pair != np.arange(32))
    assert (pair[:16] < 16).all() and (pair[16:] >= 16).all()
    with pytest.raises(ValueError):
        panel.nearest(surface.soften(surface.project(depth * 0)))
    with pytest.raises(ValueError):
        panel.observe(rgb[:20], depth[:20], trained(), expanded=False)


def test_camera_swaps_and_invalid_cases():
    rgb, depth = cases()
    rows = panel.observe(rgb, depth, trained(), expanded=True)
    data = panel.Collection(rows, np.ones(32, bool), "dev").check(True)
    assert data.views["whole"]["supported"].all()
    assert np.array_equal(data.views["other_depth"]["donor"], np.roll(np.arange(32), 1))
    assert np.array_equal(rows["other_rgb"]["rgb"], rows["other_depth"]["donor"])
    for key in ("center", "blank_rgb", "blank_depth"):
        assert not data.views[key]["supported"].any()
    rows["whole"]["paired_score"][0] += 0.1
    with pytest.raises(ValueError, match="changed a score"):
        data.check(True)


def test_resampling():
    numbers = np.repeat([0.0, 1.0, 0.1, 1.0], 32)
    result = assess.paired(dict(test=numbers))["test"]
    assert result["delta"] == pytest.approx(0.525)
    assert result["lo"] == pytest.approx(0.05) and result["hi"] == 1.0
    with pytest.raises(ValueError):
        assess.paired(dict(test=numbers[1:]))


def test_criteria():
    features = {}
    for name in panel.CLEAN + panel.CHANGES:
        columns = {k: np.arange(128, dtype=float) for k in archive.METHODS}
        features[name] = dict(
            **columns,
            supported=np.ones(128, dtype=bool),
            structure=np.zeros(128, dtype="u1"),
        )
    x = panel.Collection(features, np.ones(128, bool), "pilot")
    levels = assess.cutoffs(assess.calibrate(x), 128)
    assert not assess.analyze(x, levels)[0]["passes"]
    x.views["other_depth"][panel.SELECTED] += 300
    assert assess.analyze(x, levels)[0]["passes"]
    x.views["clean"]["supported"][0:4] = False
    assert not assess.analyze(x, levels)[0]["passes"]
    with pytest.raises(ValueError):
        assess.calibrate(x)
    with pytest.raises(ValueError):
        assess.cutoffs(levels, 127)


def test_earlier_selections_and_stage_contract(tmp_path):
    for name, key in study.PRIOR.items():
        assert study.record(study.LOCKS / (name + ".json"), key)
    with pytest.raises(ValueError, match="stage"):
        study.run(tmp_path, tmp_path, "f" * 64, tmp_path, "test", pilot=True)
