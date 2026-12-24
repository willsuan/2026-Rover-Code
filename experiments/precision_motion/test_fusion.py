"""Counterexamples for the filter, independent of the training archives."""

from dataclasses import replace
import numpy as np
import pytest

from keyframe_motion import edges as E
from keyframe_motion.test_edges import UP
from . import fusion as F, model as M, online as L, observed as O


def fixture():
    n = 14
    obs = E.acquire(
        UP, np.zeros((5 * n, 2)), np.zeros((5 * n + 1, 3)), [None] * (n + 1)
    )
    z = [L.empty() for _ in obs]
    for j in (2, 4, 8, 10, 12):
        i = j - 1
        obs[i] = replace(obs[i], delivered=True)
        e = obs[i].edges
        for k, h in enumerate(
            ([j - 2] if j != 8 else [4]) + ([j - 10] if j >= 10 else [])
        ):
            e.anchor[k] = h
            e.valid[k] = e.strong[k] = True
            e.delta[k] = [0.012 * (j - h), -0.003]
            z[i].refined[k] = True
            z[i].fine[k] = e.delta[k] * 0.92
            z[i].refinement[k, 7] = 0.9
    return obs, z


def raw(obs, z):
    return {k: v[None] for k, v in (E.arrays(obs) | O.arrays(z)).items()}


def learned(p):
    rng = np.random.default_rng(122)
    table = {k: rng.normal(0, 0.03, size=s) for k, s in M.schema(p).items()}
    if p.learned:
        table["scale"].fill(1.0)
    return M.Model(p, table)


@pytest.mark.parametrize(
    "recipe", [*F.rules(), *(F.Recipe(x) for x in F.LEARNED)], ids=lambda r: r.key
)
def test_streaming_matches_batch_with_gap(recipe):
    obs, z = fixture()
    m = learned(recipe)
    data = M.encode(m)
    reader = M.decode(data, M.digest(data))
    expected, gates = m.evaluate(raw(obs, z))
    stream = L.Filter(reader, True)
    received = [stream.step(a, b) for a, b in zip(obs, z, strict=True)]
    np.testing.assert_allclose(
        [v.pose for v in received], expected[0], atol=1e-12, rtol=0
    )
    for k in ("weights", "residual", "prediction"):
        np.testing.assert_allclose(
            [getattr(v, k) for v in received[1::2]],
            getattr(gates, k)[0],
            atol=1e-12,
            rtol=0,
        )
    assert not received[5].prediction.any()
    assert not received[7].prediction.any()
    with pytest.raises(ValueError):
        M.decode(data + b" ", M.digest(data))


def test_coarse_ablation_and_no_lookahead():
    obs, z = fixture()
    m = learned(F.Recipe("coarse"))
    a = m.evaluate(raw(obs, z))[0]
    b = m.evaluate(raw(obs, [L.empty() for _ in z]))[0]
    np.testing.assert_array_equal(a, b)
    obs[11].edges.delta[0] *= -1
    c = m.evaluate(raw(obs, z))[0]
    np.testing.assert_array_equal(a[:, :11], c[:, :11])


def test_unseen_anchor_and_abort():
    obs, z = fixture()
    stream = L.Filter(learned(F.Recipe("memory")), False)
    stream.step(obs[0], z[0])
    with pytest.raises(ValueError, match="past time"):
        stream.step(obs[1], z[1])
    with pytest.raises(ValueError, match="aborted"):
        stream.step(obs[1], z[1])


def test_unsupported_motion_cannot_accumulate():
    obs, z = fixture()
    estimator = learned(F.Recipe("direct", 0.0, 0.75))
    for i in range(2, len(z)):
        z[i] = L.empty()
        obs[i] = replace(obs[i], delivered=False, edges=obs[0].edges)
    inputs = raw(obs, z)
    poses, g = estimator.evaluate(inputs)
    assert g.prediction[0, 0, 0] > 0
    assert not g.prediction[0, 1:].any()
    # The command and gyro prior keeps evolving while the camera is blind.
    offset = poses[0, :, :2] - inputs["pose"][0, :, :2]
    np.testing.assert_allclose(offset[3] - offset[1], g.prediction[0, 0], atol=1e-14)
    np.testing.assert_allclose(np.diff(offset[3:], axis=0), 0.0, atol=1e-14)
