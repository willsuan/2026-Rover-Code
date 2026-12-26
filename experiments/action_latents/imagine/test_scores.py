"""Decision rules and proper sample score identities at the history level."""

import numpy as np
import pytest
import torch
from . import distances as ds, learn, sample, study, test_generator, views


def columns(x, y):
    return dict(zip(ds.STATS, ds.scores(x, y)[0], strict=True))


def constant():
    return torch.zeros(1, 7, 4, 15, 24, 3)


def test_energy_excludes_identical_indices():
    # 4 predictions at zero, 4 at 14. The mean distance is 7. The off-diagonal
    # distance is 14 * 32 / 56 = 8. The energy score should be 3.
    y = constant()
    x = y[None].repeat(8, 1, 1, 1, 1, 1, 1)
    x[4:] = 14
    c = columns(x, y)
    assert c["distance"] == pytest.approx(7.0)
    assert c["energy"] == pytest.approx(3.0)
    assert c["inside"] == 0 and c["inside_or_equal"] == 1
    assert c["retrieval"] == pytest.approx(1 / 7)
    assert c["rms"] == pytest.approx(7.0)
    assert c["spatial"] == 0 and c["temporal"] == 0
    assert columns(y[None] + 5, y)["energy"] == pytest.approx(5.0)
    assert columns(x, y + 7)["inside"] == 1


def test_command_swap_and_time_axis():
    y = constant() + torch.arange(7).reshape(1, 7, 1, 1, 1, 1)
    c = columns(y[None], y)
    assert c["retrieval"] == 1 and c["energy"] == 0
    assert c["other_energy"] == pytest.approx(24 / 7)
    x = y.clone()
    x[:, :, 2] += 5
    c = columns(x[None], y)
    assert c["t15"] == pytest.approx(5.0)
    assert c["t20"] == c["t10"] == c["t05"] == 0.0
    assert c["temporal"] > 0 and c["spatial"] == 0


def test_invalid_clip_and_nonfinite():
    y = constant()
    for x in (
        y[None] - 1,
        y[None] + 256,
        y[None] * float("nan"),
        y[None].repeat(2, 1, 1, 1, 1, 1, 1),
        y,
    ):
        with pytest.raises(ValueError):
            ds.scores(x, y)


def test_choice_and_pass_must_beat_both_controls():
    rows = {
        k: np.full((5, len(ds.STATS)), 3.0, dtype="f")
        for k in (*sample.SIMPLE, "flow_2", "flow_4", "flow_8")
    }
    assert study.choose(rows) == ("last", 2)
    rows["flow_4"][:, 0] = 1
    rows["gaussian"][:, 0] = 2
    assert study.choose(rows) == ("gaussian", 4)
    assert ds.describe(rows, "gaussian", "flow_4")["passes"]
    rows["flow_4"][:, 1] = 0.5
    assert not ds.describe(rows, "gaussian", "flow_4")["passes"]
    rows["flow_4"][:, 2] = np.nan
    with pytest.raises(ValueError):
        study.choose(rows)
    with pytest.raises(ValueError):
        ds.improve([], [])


def test_permutations_and_coupled_noise():
    model = learn.System()
    d = test_generator.sample(3)
    z = sample.shared(2, 3)
    assert torch.equal(z[:, 1:], sample.shared(3, 2))
    check = sample.symmetry(model, d, z, 2)
    assert max(check.values()) <= 0.002
    out = sample.predict(model, d, z, steps=(2,))
    torch.testing.assert_close(out["gaussian"], out["flow_2"])
    torch.testing.assert_close(out["flat_2"][:, :, 0], out["flat_2"][:, :, 6])
    assert not torch.equal(out["flat_2"], out["flow_2"])
    with pytest.raises(ValueError):
        sample.predict(model, d, z[:, :, 0], steps=(2,))
    with pytest.raises(ValueError):
        sample.predict(model, d, z, steps=(2, 2))


def test_scoring_keeps_auditable_examples():
    d = test_generator.sample(2)
    y = d["warp"].round().byte()
    table = views.Views(d, y, {}, "dev", "clean")
    a, check, p, cost = study.evaluate(learn.System(), table, (2,))
    assert all(len(v) == 2 for v in a.values())
    assert p[2]["samples"].shape == (8, 2, 7, 4, 15, 24, 3)
    np.testing.assert_array_equal(p[2]["measured"], y)
    assert max(check["2"].values()) < 0.002 and cost["sample"] > 0


def test_selection_fail_closed_before_opening_test():
    identity = "a" * 64
    selected = dict(
        format="view-selection-1",
        complete=True,
        model=identity,
        code=study.code(),
        simple="blend",
        steps=4,
        starts=1024,
    )
    study.validate_choice(selected, identity)
    for change in (
        dict(complete=False),
        dict(model="b" * 64),
        dict(code={}),
        dict(simple="flow_2"),
        dict(steps=4.0),
        dict(starts=128),
    ):
        with pytest.raises(ValueError):
            study.validate_choice({**selected, **change}, identity)
    with pytest.raises(ValueError):
        study.perform(None, None, None, identity, "test", pilot=True)
    with pytest.raises(ValueError):
        study.perform(None, None, None, identity, "test")
