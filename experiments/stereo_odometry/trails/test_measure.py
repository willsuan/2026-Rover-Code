"""Reject scale leakage, unaligned measurements and fictitious gap travel."""

import numpy as np
import pytest
from rover_replay.records import canonical, digest

from . import record as r, measure as m


def track(n=61, *, omitted=(), gain=1.0):
    result = []
    for i in range(n):
        t = np.eye(4)
        t[0, 3] = gain
        ok = i > 0 and i not in omitted
        result.append(
            dict(
                frame=i,
                stamp_us=100000 * i,
                reason="initial" if i == 0 else "capture_gap" if not ok else "",
                accepted=ok,
                recovery=0,
                replaced=0,
                tracks=20,
                supported=20,
                landmarks=40,
                iterations=4,
                long=10,
                refinement="",
                transform=t.tolist() if ok else None,
            )
        )
    return result


def survey(n=61):
    return np.column_stack((np.arange(n), np.zeros((n, 2))))


def test_gap_splits_all_long_chords_and_discards_the_reference_motion():
    rows = track(omitted=(5, 30), gain=1.01)
    chain = m.Chain.from_rows(rows)
    gps = survey()
    ref, dist = m.lengths(gps, {"case": chain}, 10)
    assert len(dist["case"]) == 51 and np.isnan(dist["case"]).sum() == 15
    np.testing.assert_allclose(ref, 10)
    assert m.ratio(gps, chain) == pytest.approx(1 / 1.01)
    a = m.metrics(rows, np.eye(3), gps, 1.0)
    assert not a["continuous"] and a["prefix_m"] == 4 and a["end_horizontal_m"] is None
    assert a["prefix_end_horizontal_m"] == pytest.approx(0.04)
    assert a["windows"]["10"]["measured"] == 36
    assert m.overview(rows)["longest_chain"] == 30
    with pytest.raises(ValueError):
        m.ratio(gps, m.Chain.from_rows(track(omitted=range(2, 61, 3))))


def test_lost_intervals_drop_only_matched_windows_and_fail_coverage():
    a, b = track(), track(omitted=(28,))
    gps = survey()
    paths = {"reference": a, "reduced": b}
    common = m.paired(
        gps,
        {k: m.Chain.from_rows(x) for k, x in paths.items()},
        {"reference": 1.01, "reduced": 1.0},
    )
    assert common["10"]["compared"] == common["10"]["better"] == 41
    assert common["25"]["compared"] == 11
    raw = {k: m.metrics(x, np.eye(3), gps, 1.0) for k, x in paths.items()}
    result = m.gates(a, b, raw, common)
    assert (
        not result["coverage"]
        and not result["same_gaps"]
        and not result["horizontal_terminal"]
    )
    assert result["ten_m_improved"]
    assert not m.gates(
        a,
        a,
        raw,
        m.paired(
            gps,
            {k: m.Chain.from_rows(a) for k in paths},
            {"reference": 1.0, "reduced": 1.0},
        ),
    )["ten_m_improved"]


def test_only_development_routes_determine_one_scale_per_algorithm(
    tmp_path, monkeypatch
):
    seen = []

    def mock(root, folder, n):
        seen.append(n)
        gain = {22: 1.02, 21: 1.0, 8: 1.01}[n]
        return (
            {"reference": track(gain=1.02), "reduced": track(gain=gain)},
            {"candidate": str(n)},
            np.eye(3),
            survey(),
        )

    monkeypatch.setattr(m, "aligned", mock)
    path = tmp_path / "selection.json"
    key = m.fit(None, None, path)
    assert tuple(seen) == r.DEVELOPMENT
    assert m.fit(None, None, path, True) == key
    lock = m.load_scale(path, key)
    assert lock["factors"] == pytest.approx(
        {"reference": 1 / 1.02, "reduced": 1 / 1.01}
    )
    lock["factors"]["reduced"] = 0.99
    raw = canonical(lock)
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        m.load_scale(path, key)
    with pytest.raises(ValueError):
        m.load_scale(path, digest(raw))


def test_sealed_frames_reject_reordering_and_substitution(tmp_path):
    route = r.route(22)
    obs = track(route.last - route.first + 1)
    for row in obs:
        row["frame"] += route.first
    raw = canonical(
        dict(method="reduced", identity=r.identity(route), observations=obs)
    )
    path = r.artifact(tmp_path, route.number, "reduced")
    assert r.write(path, raw) == digest(raw)
    assert r.load(tmp_path, route, "reduced") == (obs, digest(raw))
    with pytest.raises(ValueError):
        r.write(path, raw + b" ", True)
    obs[5]["frame"] -= 1
    path.write_bytes(
        canonical(dict(method="reduced", identity=r.identity(route), observations=obs))
    )
    with pytest.raises(ValueError):
        r.load(tmp_path, route, "reduced")
    with pytest.raises(ValueError):
        r.route(0)
    with pytest.raises(ValueError):
        r.reader(None, "wrong")
