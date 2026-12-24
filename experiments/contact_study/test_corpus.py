import numpy as np
import pytest

from . import corpus, scenarios


def test_variations_share_requests_but_change_only_named_effects():
    for j in range(28):
        t, lag, g = [
            scenarios.scenario(884129, s, j) for s in ("test", "lag_grip", "geometry")
        ]
        for alt in (lag, g):
            assert alt.sensor == t.sensor and alt.image_seed == t.image_seed
            np.testing.assert_array_equal(alt.plans, t.plans)
            np.testing.assert_array_equal(alt.past, t.past)
        assert min(lag.motor["delay"]) > max(t.motor["delay"])
        assert lag.scene.grip < t.scene.grip
        assert g.scene == t.scene and g.motor == t.motor
        if t.variants[1].patches:
            assert len(g.variants[1].patches) == 2
            assert t.variants[1].patches[0].height < g.variants[1].patches[0].height
            assert t.variants[1].patches[0].height == lag.variants[1].patches[0].height
        assert not np.array_equal(
            t.plans, scenarios.scenario(884129, "calibration", j).plans
        )
        assert not np.array_equal(t.plans, scenarios.scenario(884129, "fit", j).plans)


def test_invalid_index_and_domain():
    for k, i in (("other", 0), ("fit", -1), ("test", True), ("lag_grip", 1024)):
        with pytest.raises(ValueError):
            scenarios.scenario(100, k, i)


def test_substep_contact_integrity():
    a = {
        k: np.zeros((2, *v), dtype=corpus.DTYPES.get(k, "<f4"))
        for k, v in corpus.SIZES.items()
    }
    a["first_ms"].fill(65535)
    corpus.check(a, "fit", 2)
    a["sampled"][0, 0, 0] = True
    with pytest.raises(ValueError):
        corpus.check(a, "fit", 2)
    a["touch"][0, 0, 0] = True
    a["peak"][0, 0] = 20.0
    for first in (65535, 23, 102):
        a["first_ms"][0, 0] = first
        with pytest.raises(ValueError):
            corpus.check(a, "fit", 2)
    a["first_ms"][0, 0] = 100
    corpus.check(a, "fit", 2)
    with pytest.raises(ValueError):
        corpus.check(a, "test", 2)


def test_checkpoint_resume_validation_and_native_parity(tmp_path):
    pytest.importorskip("mujoco")
    pytest.importorskip("_contact_sampling")
    desc = corpus.recipe(884129, "test", 2, 1)
    first = corpus.build(tmp_path, desc, workers=2)
    assert corpus.build(tmp_path, desc) == first
    assert corpus.build(tmp_path, desc, native=False, verify=True) == first
    _, entries, _ = corpus.catalog(tmp_path, "test")
    folder = tmp_path / "test"
    a = corpus.load(folder, entries[0], "test")
    assert a["substitute"].shape == a["disparity"].shape
    target = folder / entries[0]["name"]
    target.write_bytes(target.read_bytes()[:-5])
    with pytest.raises(ValueError, match="checksum"):
        corpus.load(folder, entries[0], "test")
    with pytest.raises(ValueError, match="conflict"):
        corpus.build(tmp_path, desc)
