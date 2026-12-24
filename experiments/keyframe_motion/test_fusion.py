"""Independent streaming, batch, and differentiable solutions of the same graph."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest

from . import design as D, edges as E, model as M, online as O
from .test_edges import UP, REQUESTS, RATES, view


def miniature(arm):
    if arm == "fixed":
        return M.Model(D.Recipe("fixed", "dense"), {})
    if arm == "tuned":
        return M.Model(D.Recipe("tuned", "sparse", (0.5, 0.75)), {})
    p = D.Recipe(arm, D.schedule(arm))
    rng = np.random.default_rng(5432)
    weights = {k: rng.normal(0, 0.06, s) for k, s in M.schema(p).items()}
    weights["scale"][:] = 0.5
    return M.Model(p, weights)


def generate(seed=42, n=53, absent=(0, 4, 14, 16, 18, 20, 22, 46, 48, 50, 52)):
    rng = np.random.default_rng(seed)
    frames = []
    seen = [] if 0 in absent else [0]
    for i in range(1, n + 1):
        sent = i % 2 == 0 and i not in absent
        a = np.full(2, -1, dtype="i4")
        if sent:
            if seen and i - seen[-1] <= E.MAXIMUM:
                a[0] = seen[-1]
                if i - E.LONG in seen and i - E.LONG != a[0]:
                    a[1] = i - E.LONG
            seen.append(i)
        valid = (a >= 0) & (rng.random(2) > 0.12)
        strong = valid & (rng.random(2) > 0.15)
        delta = rng.normal(0, 0.025, (2, 2)) * valid[:, None]
        feat = rng.normal(0, 0.3, (2, E.WIDTH)) * (a >= 0)[:, None]
        edges = E.Edges(a, delta, feat, valid, strong)
        frames.append(
            E.Update(i, rng.normal(size=3), rng.normal(size=E.BODY), sent, edges)
        )
    return frames


def stack(*cases):
    rows = [E.arrays(x) for x in cases]
    return {k: np.stack([x[k] for x in rows]) for k in rows[0]}


@pytest.mark.parametrize("arm", ("fixed", "tuned", *D.LEARNED))
def test_stream_matches_offline_and_never_mutates_a_past_pose(arm):
    model = miniature(arm)
    raw = M.encode(model)
    reader = M.decode(raw, M.digest(raw))
    cases = [generate(), generate(43, absent=()), generate(44, absent=range(54))]
    x = stack(*cases)
    positions, mass, bias = model.evaluate(x)
    for i, rows in enumerate(cases):
        f = O.Filter(reader, i == 1)
        saved = []
        for j, row in enumerate(rows):
            y = f.advance(row)
            saved.append(y)
            assert y.pose[2] == row.pose[2]
            assert len(f._h) <= E.MAXIMUM // 2
            assert len(f._seen) <= E.MAXIMUM // 2
            if j % 2:
                np.testing.assert_allclose(
                    y.mass, mass[i, j // 2], rtol=0, atol=1.0e-14
                )
                np.testing.assert_allclose(
                    y.shift, bias[i, j // 2], rtol=0, atol=1.0e-14
                )
            else:
                assert y.reason == "between"
            assert np.linalg.norm(y.shift) <= D.LIMIT * (1 - y.mass[0]) + 1.0e-15
            assert not y.mass[1:][~y.valid].any()
        np.testing.assert_allclose(
            [q.pose for q in saved], positions[i], rtol=0, atol=1.0e-14
        )
    np.testing.assert_array_equal(positions[2], x["pose"][2])
    assert np.count_nonzero(bias[2]) == 0


def test_odd_slot_and_disabled_edge_blindness():
    x = stack(generate(absent=()))
    changed = {k: v.copy() for k, v in x.items()}
    changed["statistics"][:, :, 1] = 100
    changed["delta"][:, :, 1] = 50
    changed["statistics"][:, ::2] = 120
    changed["delivered"][:, ::2] = True
    # Optional annotations are not features.
    changed["truth"] = np.full_like(x["pose"], np.nan)
    for arm in ("short", "short_bias"):
        m = miniature(arm)
        for first, second in zip(m.evaluate(x), m.evaluate(changed), strict=True):
            np.testing.assert_array_equal(first, second)


def test_prefix_invariance_and_inertial_frame_rotation():
    m = miniature("dense_bias")
    x = stack(generate(absent=()))
    before = m.evaluate(x)[0]
    half = m.evaluate({k: v[:, :23] for k, v in x.items()})[0]
    np.testing.assert_allclose(half, before[:, :23], atol=1.0e-14, rtol=0)
    yaw = 1.43
    x["pose"][..., :2] = D.rotate(x["pose"][..., :2], yaw)
    x["pose"][..., 2] += yaw
    x["delta"] = D.rotate(x["delta"], yaw)
    after = m.evaluate(x)[0]
    np.testing.assert_allclose(
        D.rotate(before[..., :2], yaw), after[..., :2], rtol=0, atol=1.0e-14
    )


def test_invalid_graph_stops_stream_and_weights_cannot_be_changed():
    m = miniature("sparse")
    with pytest.raises(ValueError):
        m.weights["scale"].flags.writeable = True
    with pytest.raises(TypeError):
        m.weights["scale"] = np.zeros(2)
    with pytest.raises(ValueError, match="profile"):
        M.decode(M.encode(m) + b" ", M.digest(M.encode(m)))
    rows = generate(n=2, absent=())
    bad = replace(rows[1].edges, anchor=np.array([2, -1]))
    f = O.Filter(m, True)
    f.advance(rows[0])
    with pytest.raises(ValueError, match="order"):
        f.advance(replace(rows[1], edges=bad))
    with pytest.raises(ValueError, match="aborted"):
        f.advance(rows[1])


def test_tracker_discards_invalid_stream():
    t = O.Tracker(UP, view(), miniature("short"))
    t.update(1, REQUESTS, RATES, None)
    y = t.update(2, REQUESTS, RATES, view())
    assert y.valid[0] and y.reason == "updated"
    with pytest.raises(ValueError):
        t.update(3, REQUESTS, RATES, view())
    with pytest.raises(ValueError, match="aborted"):
        t.update(3, REQUESTS, RATES, None)


def test_triangular_solve_with_duplicate_anchors_and_missing_edges():
    torch = pytest.importorskip("torch")
    from . import train

    x = stack(generate(n=50), generate(n=50, absent=()))
    for arm in ("instant", "dense_bias", "sparse", "short_bias"):
        p = D.Recipe(arm, D.schedule(arm))
        z = D.prepare(x, p)
        network = train.Network(p)
        center = np.zeros(D.WIDTH)
        scale = np.ones(D.WIDTH)
        b = train.tensors(z, x, x["pose"], center, scale)
        got = network(b)
        pred = network.export(center, scale).evaluate(x)[0]
        np.testing.assert_allclose(
            got.detach().numpy(),
            pred[..., :2] - x["pose"][..., :2],
            atol=1.0e-6,
            rtol=0.0,
        )
        train.objective(got).backward()
        assert all(torch.isfinite(q.grad).all() for q in network.parameters())
