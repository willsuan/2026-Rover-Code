"""Check projection, missing constraints, state bounds and native equivalence."""

from dataclasses import replace
import numpy as np
import pytest

from keyframe_motion import edges as E
from keyframe_motion.test_edges import view, UP, REQUESTS, RATES
from visual_motion import profile
from . import direct as D, observed as O


def samples(steps, lost=(), *, blank=False):
    frame = view(blank)
    images = [
        None if i in lost else object() if i % 2 else frame for i in range(steps + 1)
    ]
    return images, E.acquire(
        UP, np.zeros((5 * steps, 2)), np.zeros((5 * steps + 1, 3)), images
    )


def test_identical_views_and_long_bases():
    images, observations = samples(16)
    z = O.replay(UP, images, observations, fast=False)
    assert z["refined"].sum(axis=0).tolist() == [8, 4]
    assert not z["refined"][::2].any()
    assert np.max(abs(z["fine"])) < 0.0005
    assert (z["refinement"][z["refined"], 7] > 0.9).all()
    assert np.isfinite(z["refinement"]).all()


def test_flat_texture():
    images, observations = samples(14, blank=True)
    z = O.replay(UP, images, observations, fast=False)
    assert not any(x.any() for x in z.values())


def test_gaps_time_out():
    images, observations = samples(30, {0, 2, 4, *range(8, 21)})
    z = O.replay(UP, images, observations, fast=False)
    assert not z["refined"][:23].any()
    assert z["refined"][23, 0]
    assert not z["refined"][:, 1].any()
    s = O.Reader(UP, images[0], fast=False)
    for o in observations:
        s.step(o, images[o.index] if o.index % 2 == 0 else None)
        assert len(s._frames) <= 7


def test_before_and_after_refusal():
    images, observations = samples(2)
    broken = observations[-1]
    broken.edges.anchor[0] = 2
    s = O.Reader(UP, images[0], fast=False)
    s.step(observations[0], None)
    with pytest.raises(ValueError):
        s.step(broken, images[-1])
    with pytest.raises(ValueError, match="aborted"):
        s.step(broken, images[-1])


def test_direction_marginalizes_nuisance_parameters():
    # The large apparent longitudinal information is almost all shared with z.
    x = np.diag([100.0, 4.0, 1.0, 2.0])
    x[0, 2] = x[2, 0] = np.sqrt(99.0)
    u, v, c, s = D.direction(x)
    np.testing.assert_allclose([u, v, c, s], [0.0, np.log(4), -0.6, 0.0], atol=1e-10)
    with pytest.raises(O.plane.Lost):
        D.direction(np.diag([0.0, 4.0, 1.0, 1.0]))


def test_surface_hypotheses_expire(monkeypatch):
    img = view()
    pixels = E.observer.snapshot(img)
    obs = E.Observation(0, np.zeros(3), np.eye(3), pixels)
    values = iter([np.array([0.01, 0, 0.05]), np.array([-0.01, 0, -0.04]), None])
    monkeypatch.setattr(O, "plane_from_pair", lambda *a: next(values))
    s = O.Surface(False)
    assert s.update(0, obs)[6] == 1
    assert s.update(2, obs)[6] == 0
    assert s.update(4, obs)[6] == 0
    assert s.update(18, None)[6] == 0
    assert not s.update(44, None).any()


def test_recycling_cannot_change_the_past():
    images, obs = samples(2)
    src = view()
    start = O.Reader(UP, src, fast=False)
    src.left.fill(0)
    src.right.fill(0)
    start.step(obs[0], None)
    a = start.step(obs[1], images[-1])
    b = O.replay(UP, images, obs, fast=False)
    for k in vars(a):
        np.testing.assert_array_equal(getattr(a, k), b[k][-1])


def test_cannot_substitute_an_odd_observation():
    init = view()
    s = O.Reader(UP, init, fast=False)
    row = E.Frontend(UP, init).update(1, REQUESTS, RATES, None)
    with pytest.raises(ValueError):
        s.step(row, init)


@pytest.mark.parametrize("issue", ["nan", "steps", "second", "rotation", "size"])
def test_direct_invalid(issue):
    pair = D.images(E.observer.snapshot(view()))
    g = np.zeros(2)
    rotation = np.stack([np.eye(3)] * 2)
    if issue == "nan":
        g[0] = np.nan
    if issue == "rotation":
        rotation[1, 0, 0] = -1
    if issue == "size":
        g[1] = 2.7
    with pytest.raises(ValueError):
        D.align(
            pair,
            pair[:1] if issue == "second" else pair,
            rotation,
            g,
            profile.load()[1],
            iterations=0 if issue == "steps" else 3,
            fast=False,
        )


@pytest.mark.parametrize(
    "view_name", ["normal", "pitch", "raised", "bands", "soft", "gap"]
)
def test_native_equivalence_on_real_pixel_warps(view_name):
    pytest.importorskip("_ground_alignment")
    from . import panels as P

    case = P.example(P.PILOT[1], 3, view_name, "hard", "probe").case
    case = replace(
        case, dropped=tuple(sorted(set(range(1, 50, 2)) | set(case.dropped)))
    )
    s, _ = P.scene.acquire(case)
    mount = profile.load()[1]
    transform = mount.body_from_optical.copy()
    obs = E.acquire(s.start_up, s.command, s.gyro, s.frames)
    a = O.replay(s.start_up, s.frames, obs)
    b = O.replay(s.start_up, s.frames, obs, fast=False)
    assert a["refined"].any()
    np.testing.assert_array_equal(mount.body_from_optical, transform)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-7, atol=1e-8)
    if view_name in ("pitch", "raised"):
        assert a["refinement"][:, :, 15].any()
