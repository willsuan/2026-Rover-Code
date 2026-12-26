from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest
from static_witness import evidence as E
from table_witness.fixture import surveyed
from rover_replay.records import digest

from . import audit, depth as D

RECEIPT = digest(b"synthetic-source")


def burst(n, *, holes=0, missing=0):
    cv.setNumThreads(1)
    rng = np.random.default_rng([7199, n])
    cameras = surveyed()
    out = []
    for eye in D.pair(cameras):
        grid = D.Rays.build(eye)
        h = rng.normal(0, 2.7, (n, 160, 160))
        h[:, 75:93, 66:89] += 20
        h[:, 86:95, 97:104] += 12
        z = (h - grid.origin[2]) / grid.axial / 1000
        z[rng.random(z.shape) < holes] = np.nan
        z[:missing] = np.nan
        out.append(z)
    return cameras, np.asarray(out, np.float32)


@pytest.mark.parametrize("n", [5, 9])
@pytest.mark.parametrize(
    "holes,missing", [(0, 0), (0.25, 1), (0.45, 2), (0.94, 0), (1.0, 0)]
)
def test_cloud_matches_original_exactly(n, holes, missing):
    cameras, z = burst(n, holes=holes, missing=missing)
    raw = z.tobytes()
    expected = E.clouds(cameras, z, n)
    grids = tuple(map(D.Rays.build, D.pair(cameras)))
    actual = D.clouds(grids, z, n)
    audit.checked(expected, actual)
    assert raw == z.tobytes()
    assert not any(g.ray.flags.writeable or g.scale.flags.writeable for g in grids)


def test_preparation_is_bound_to_source_and_physical_cameras():
    cameras, old = burst(9)
    _, current = burst(5)
    origin = D.Source.prepare((cameras, old), RECEIPT)
    relabeled = [dict(c, calibration_id=f"new-{j}") for j, c in enumerate(cameras)]
    measured = origin.current(relabeled, current, RECEIPT)
    audit.checked(E.clouds(cameras, current, 5), measured)
    moved = [dict(c, focal_px=c["focal_px"] + 1.0) for c in cameras]
    with pytest.raises(ValueError, match="unmatched"):
        origin.current(moved, current, RECEIPT)
    with pytest.raises(ValueError, match="unmatched"):
        D.stage(origin, cameras, current, E.Change(), None)
    with pytest.raises(ValueError, match="unmatched"):
        origin.current(cameras, current, digest(b"other"))
    with pytest.raises(ValueError, match="receipt"):
        D.Source.prepare(None, RECEIPT)
    with pytest.raises(ValueError, match="receipt"):
        D.Source.prepare((cameras, old), "unknown")
    with pytest.raises(ValueError, match="duplicate"):
        D.Source.prepare(([cameras[0]] * 2, old), RECEIPT)


@pytest.mark.parametrize(
    "fault", ["shape", "duplicate", "infinite", "zero", "dtype", "negative", "over"]
)
def test_invalid_depth_is_never_repaired(fault):
    c, z = burst(5, holes=0.3)
    if fault == "shape":
        z = z[..., :-1]
    if fault == "dtype":
        z = z.astype(float)
    if fault == "zero":
        z[0, 2, 55, 95] = 0
    if fault == "negative":
        z[1, 4, 99, 25] = -0.1
    if fault == "over":
        z[0, 0, 9, 9] = 5.1
    if fault == "infinite":
        z[1, 0, 0, 0] = np.inf
    if fault == "duplicate":
        z[1, 3] = z[0, 0]
        z[1, 3].view(np.uint32)[np.isnan(z[1, 3])] = 0x7FC00010
    with pytest.raises(ValueError):
        E.clouds(c, z, 5)
    with pytest.raises(ValueError):
        D.validate(z, 5)


@pytest.mark.parametrize("n", [3, 63, 64, 65, 177, 1024])
def test_nearest_overlap_and_repeated_coordinates(n):
    rng = np.random.default_rng(77930)
    before = rng.normal(size=(320, 3)) * [30, 50, 12]
    after = rng.normal(size=(n, 3)) * [30, 50, 12]
    after[0] = before[-1]
    before[1] = before[0]
    for delta in (E.Change(), E.Change((6.7, -1.1), 0.0163)):
        expected = E.agreement(before, after, delta)
        actual = D.agreement(before.T.copy(), delta.apply(after[:, :2]), after[:, 2])
        assert expected.tobytes() == actual.tobytes()


def test_identical_original_cold_and_prepared_measurements():
    previous = burst(9)
    cameras, depth = burst(5)
    source = D.Source.prepare(previous, RECEIPT)
    change = E.Change((2.0, 7.0), 0.016)
    expected = E.measure(E.clouds(*previous, 9), E.clouds(cameras, depth, 5), change)
    assert expected["reason"] == "ok"
    for old in (previous, source):
        assert D.stage(old, cameras, depth, change, RECEIPT) == expected
    assert D.stage(None, cameras, depth, change, None)["reason"] == "missing_history"
    stale = replace(source.clouds[0], sigma_mm=99.0)
    with pytest.raises(ValueError, match="changed"):
        audit.checked(source.clouds, (stale, source.clouds[1]))
