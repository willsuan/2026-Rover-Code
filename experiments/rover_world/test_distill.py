from dataclasses import replace

import numpy as np
import pytest

from .context import Context
from .forecast import Ensemble
from .predict import Model, shapes
from .test_kinematics import fixture


def test_mixed_commands_and_imitated_targets_stay_out_of_evidence():
    torch = pytest.importorskip("torch")
    from .distill import student_examples, interpolate
    from .train import Recipe

    data = replace(fixture(), name="hd2_tile")
    cfg = Context.fit(data)
    model = Model(
        {cfg.name: cfg},
        {k: np.zeros(v, dtype=np.float32) for k, v in shapes(4).items()},
        "unit",
        {},
    )
    original = data.path.copy()
    teacher = Ensemble([model])
    recipe = Recipe(imitate=0.5, novel=0.5, mirror=False)
    samples = student_examples(
        recipe, model.context, {data.name: data}, teacher, device="cpu"
    )
    assert np.array_equal(data.path, original)
    n = len(data.row)
    assert samples.features.shape[0] == 2 * n
    np.testing.assert_allclose(
        samples.wheel_label[:n], data.wheel / cfg.nominal.scale, atol=1e-6
    )
    assert torch.all(samples.observed_wheels[:n] == 1)
    assert torch.all(samples.observed_wheels[n:] == 0)
    assert torch.all(samples.weights[n:] <= recipe.novel)
    truth = teacher.predict(cfg.name, data.query).path
    np.testing.assert_allclose(
        samples.path_label[:n], 0.5 * (original[:, 1:] + truth), atol=1e-6
    )
    q = interpolate(data.query, np.random.default_rng(82))
    assert not np.allclose(data.query.commands, q.commands)
    assert np.max(abs(q.commands)) <= np.max(abs(data.query.commands))


def test_no_missing_teacher_or_teacher_only_fit():
    pytest.importorskip("torch")
    from .train import Recipe, learn

    with pytest.raises(ValueError):
        Recipe(imitate=1)
    with pytest.raises(ValueError, match="teachers"):
        learn(Recipe(imitate=0.5), {}, {}, {}, device="cpu")
