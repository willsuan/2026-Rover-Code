"""The factorization should preserve the local distribution before rescaling."""

from dataclasses import replace

import pytest
import torch

from . import field, joint, joint_train, learn, sample, views
from .test_generator import sample as exposure


def prepared():
    joint_train.setup()
    d = exposure()
    y = views.baseline(d, "rows") + 10 * torch.randn_like(d["warp"])
    info = views.Views(d, y.clamp(0, 255).byte(), {}, "fit", "clean")
    base = learn.System()
    learn.condition(base, info)
    model = joint.Joint(base)
    return info, base, model


def test_perpendicular_details_and_original_law():
    data, base, model = prepared()
    v = torch.randn(7, 40, 108)
    y, r = model.basis.separate(v)
    torch.testing.assert_close(model.basis.join(y, r), v)
    assert joint.level(r).abs().max() < 2e-5
    color = base.after.color
    tiny = joint.level(color)
    eye = model.basis.white
    torch.testing.assert_close(
        (tiny @ eye).T @ (tiny @ eye), torch.eye(4), atol=3e-6, rtol=1e-5
    )
    torch.testing.assert_close(
        tiny.T @ model.basis.separate(color)[1],
        torch.zeros((4, 108)),
        atol=2e-5,
        rtol=2e-5,
    )
    d = data.observed
    x, mu = joint.evidence(base, d)
    torch.testing.assert_close(mu, base.mean(d))
    noise = sample.shared(0, len(data))
    with pytest.raises(ValueError, match="fit spatial"):
        model.draw(base, x, noise)
    original = torch.linalg.inv(eye)
    factor = torch.kron(torch.eye(40), original.T.contiguous())
    model.coherent.copy_(factor)
    model.scaled.copy_(factor)
    draws = model.draw(base, x, noise)
    for name, outputs in draws.items():
        torch.testing.assert_close(
            outputs,
            draws["gaussian"].expand_as(outputs),
            rtol=1e-4,
            atol=1e-4,
            msg=name,
        )


def test_conditional_rescaling_and_recovery():
    data, base, model = prepared()
    x, mu = joint.evidence(base, data.observed)
    probe = joint.training_matrix(base, model, data)
    altered = replace(data, targets=255 - data.targets)
    other = joint.training_matrix(base, model, altered)
    assert torch.equal(probe.features, other.features)
    assert not torch.equal(probe.brightness, other.brightness)
    with pytest.raises(ValueError, match="development only"):
        joint.training_matrix(base, model, replace(data, part="test"))
    with pytest.raises(ValueError, match="number of epochs"):
        joint_train.fit(model, probe, probe, 0)
    parent = joint_train.encode(base)
    _, history = joint_train.fit(model, probe, probe, 2)
    assert len(history) == 2 and joint_train.encode(base) == parent
    assert not torch.equal(model.scaled, model.coherent)
    raw = joint_train.encode(model)
    restored = joint_train.decode(base, raw)
    assert joint_train.encode(restored) == raw
    n = sample.shared(5, 3)
    old = sample.predict(base, data.observed, n, steps=(2,), controls=False)
    current = joint.sample_variants(base, model, data.observed, n)
    assert torch.equal(old["gaussian"], current["gaussian"])
    assert not torch.equal(old["gaussian"], current["combined"])
    outputs = model.draw(base, x, n)
    lo = model.basis.separate(outputs["local"] - base.after.center)[0]
    true = (
        joint.level(outputs["gaussian"] - base.after.center)
        * model.scales(x).exp()[..., :4]
    )
    torch.testing.assert_close(lo, true, atol=1e-5, rtol=1e-4)
    for a, b in zip(
        current.values(),
        joint.sample_variants(base, restored, data.observed, n).values(),
        strict=True,
    ):
        assert a.shape == (8, 3, 7, 4, 15, 24, 3) and torch.equal(a, b)
    with pytest.raises(ValueError, match="draw and"):
        model.draw(base, x, n[:1])
    model.coherent[1, 2] = 1.0
    with pytest.raises(ValueError, match="covariance factor"):
        joint_train.decode(base, joint_train.encode(model))


def test_duplicate_commands_are_exchangeable():
    data, base, model = prepared()
    model.calibrate(joint.training_matrix(base, model, data))
    d = sample.pooled(data.observed)
    for a in joint.sample_variants(
        base, model, d, sample.shared(2, len(data))
    ).values():
        torch.testing.assert_close(a, a[:, :, :1].expand_as(a), atol=0.001, rtol=0)
    with pytest.raises(ValueError, match="clip matrix"):
        joint.lower_factor(torch.ones(2, 7, 40, 3))
    assert field.norm(d).shape == (len(data), 1, 1, 1)
