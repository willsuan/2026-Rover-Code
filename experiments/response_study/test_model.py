import io
import numpy as np
import pytest

from rover_dynamics.observations import Query, History
from rover_replay.records import canonical, digest
from . import encoding as enc, predict


def fixture(n=3):
    rng = np.random.default_rng(18)
    h = History(
        rng.normal(0, 0.24, (n, 20, 2)).astype("f4"),
        rng.normal(0, 0.8, (n, 20, 6)).astype("f4"),
        rng.normal(0, 0.13, (n, 20)).astype("f4"),
    )
    return Query(h, rng.normal(0, 0.3, (n, 30, 2)).astype("f4"))


def weights(width=16):
    rng = np.random.default_rng(839)
    return {
        k: rng.normal(0, 0.1, size).astype("f4")
        for k, size in predict.shape(width).items()
    }


def test_reflection_changes_both_measured_side_rates_and_yaw():
    q = fixture()
    a = enc.encode(q, "hybrid")
    b = enc.encode(q.mirrored(), "hybrid")
    np.testing.assert_array_equal(b.observations, enc.reflect_history(a.observations))
    np.testing.assert_allclose(b.future, enc.reflect_plan(a.future), atol=1e-6)
    np.testing.assert_allclose(b.stats, enc.reflect_metadata(a.stats), atol=1e-6)
    np.testing.assert_allclose(
        b.base, a.base[:, :, [1, 0, 2, 3, 4, 5]] * [1, 1, -1, 1, -1, -1], atol=1e-6
    )


@pytest.mark.parametrize("kind", enc.KINDS)
def test_model_is_causal_mirrored_and_reusable(kind):
    m = predict.Model(kind, 16, weights(), "test")
    q = fixture()
    actual = m.predict(q)
    changed = q.plan.copy()
    changed[:, 6:] = 0.0
    new = m.predict(Query(q.history, changed))
    np.testing.assert_allclose(new.path[:, :6], actual.path[:, :6], atol=1e-6)
    flipped = m.predict(q.mirrored())
    np.testing.assert_allclose(flipped.path, actual.path * [1, -1, -1], atol=1e-6)
    ctx = m.condition(q.history.take(slice(0, 1)))
    menu = ctx.predict(q.plan[:, :12])
    np.testing.assert_allclose(menu.fields[0], actual.fields[0, :12], atol=1e-6)
    for j in range(3):
        np.testing.assert_allclose(
            menu.path[j], ctx.predict(q.plan[j : j + 1, :12]).path[0], atol=1e-6
        )
    with pytest.raises(ValueError):
        ctx.predict(q.plan * 100.0)


@pytest.mark.parametrize("kind", enc.KINDS)
def test_equilibrium_and_delayed_start(kind):
    m = predict.Model(kind, 16, weights(), "test")
    q = fixture()
    zeros = History(*(np.zeros_like(a) for a in vars(q.history).values()))
    plan = np.zeros_like(q.plan)
    assert not m.condition(zeros).predict(plan).fields.any()
    plan[:, 8:12] = 0.35
    result = m.condition(zeros).predict(plan)
    assert not result.path[:, :8].any()
    assert result.path[:, 9:].any()


@pytest.mark.parametrize("kind", enc.KINDS)
def test_network_matches_portable_implementation(kind):
    torch = pytest.importorskip("torch")
    from . import network as n

    torch.manual_seed(951)
    q = fixture(9)
    x = enc.encode(q, kind)
    model = n.Response(n.Config(kind, width=16))
    w = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}

    def duo(a, reflection):
        return torch.from_numpy(np.stack((a, reflection(a)), axis=1))

    batch = n.Batch(
        duo(x.observations, enc.reflect_history),
        duo(x.stats, enc.reflect_metadata),
        duo(x.future, enc.reflect_plan),
        torch.from_numpy(x.base),
        torch.from_numpy(enc.activity(x.observations, x.future)),
        None,
        None,
    )
    output = model(batch).detach().numpy()
    reference = predict.Model(kind, 16, w, "test").predict(q)
    np.testing.assert_allclose(output, reference.fields, rtol=1e-5, atol=1e-6)


def test_model_archive_rejects_invalid_identity_and_shapes(tmp_path):
    buf = io.BytesIO()
    np.savez(buf, **weights())
    raw = buf.getvalue()
    spec = dict(
        format="rolling-response-1",
        scope="synthetic",
        config={"kind": "direct", "width": 16},
        data=dict(fit="x", dev="y"),
        sha256=digest(raw),
    )
    path = tmp_path / "parameters.npz"
    path.write_bytes(raw)
    (tmp_path / "model.json").write_bytes(canonical(spec) + b"\n")
    assert predict.Model.load(tmp_path).width == 16
    with pytest.raises(ValueError):
        predict.Model.load(tmp_path, expected="unknown")
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="identity"):
        predict.Model.load(tmp_path)
    bad = weights()
    bad["head.2.bias"][0] = np.inf
    with pytest.raises(ValueError):
        predict.Model("hybrid", 16, bad, "test")
