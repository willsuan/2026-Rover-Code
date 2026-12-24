from dataclasses import replace

import numpy as np
import pytest

from .evaluate import intervene, perturb, screens
from .intervals import deviations, features, Scale, Envelope, threshold
from .response import Population
from .test_response import fixture


def test_maximum_horizon_uses_all_states_but_excludes_runout():
    path = np.zeros((2, 30, 3))
    actual = path.copy()
    actual[0, 8, :] = [3, 4, 0.5]
    actual[0, 19, 2] = -4
    actual[1, 20] = [6, 2, 1]
    np.testing.assert_array_equal(deviations(path, actual), [[5, 4], [0, 0]])
    with pytest.raises(ValueError):
        deviations(path, actual[:1])


def test_joint_rank_uses_complete_drives():
    x = np.zeros((99, 1))
    residual = np.ones((99, 2))
    scale = Scale.fit(x, residual, constant=True)
    residual[:, 1] = np.arange(1, 100)
    b = Envelope.calibrate(scale, x, residual)
    assert threshold(np.arange(1, 100)) == 95
    np.testing.assert_allclose(b.radii(x), 95, atol=1e-12)
    summary = b.summary(x, residual)
    assert summary["covered"] == 95
    residual[0, 0] = 96
    assert b.summary(x, residual)["covered"] == 94
    with pytest.raises(ValueError, match="few"):
        threshold(np.arange(14))
    with pytest.raises(ValueError):
        Envelope.calibrate(scale, x, residual[:15])
    with pytest.raises(ValueError):
        Scale.fit(x, np.full((99, 2), np.nan))


def test_context_preserves_independent_labels():
    d = fixture(count=73)
    m = Population.fit(d)
    dev = replace(fixture(72, 42), split="dev", manifest="d")
    cal = replace(fixture(65, 43), split="calibration", manifest="c")
    models = screens(dev, cal, m)
    p = m.predict(d.query)
    x = features(d.query, p)
    for env in models.values():
        r = env.radii(x)
        assert r.shape == (73, 2) and np.isfinite(r).all()
    with pytest.raises(ValueError):
        screens(dev, replace(cal, manifest="d"), m)


def test_matched_intervention_and_sensor_stress():
    data = fixture()
    ref = replace(data, split="reference")
    other = replace(data, split="curbs")
    assert intervene(ref, other)["mean_position_change_m"] == 0
    with pytest.raises(ValueError, match="preserve"):
        intervene(ref, replace(fixture(seed=20), split="lag"))
    for label in ("late", "noise", "gyro_bias", "encoder"):
        changed = perturb(ref.query.history, label, 2)
        changed.validate()
        original = ref.query.history
        np.testing.assert_array_equal(changed.actions, original.actions)
        assert not (
            np.array_equal(changed.encoder, original.encoder)
            and np.array_equal(changed.gyro, original.gyro)
        )
    with pytest.raises(ValueError):
        perturb(ref.query.history, "unknown", 7)


def test_recipe_mismatch_fails_before_scoring(tmp_path):
    from .episodes import SPLITS
    from .evaluate import confirm_recipe
    from rover_replay.records import canonical

    for k in SPLITS:
        (tmp_path / k).mkdir()
        (tmp_path / k / "recipe.json").write_bytes(
            canonical(dict(seed=45, partition=k, episodes=50))
        )
    confirm_recipe(tmp_path)
    f = tmp_path / "lag/recipe.json"
    f.write_bytes(canonical(dict(seed=45, partition="lag", episodes=52)))
    with pytest.raises(ValueError, match="unequal"):
        confirm_recipe(tmp_path)
    f.write_bytes(canonical(dict(seed=15, partition="lag", episodes=50)))
    with pytest.raises(ValueError, match="disagree"):
        confirm_recipe(tmp_path)
