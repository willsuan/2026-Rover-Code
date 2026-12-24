"""The calibration changes only the camera and remains disjoint by motion."""

from dataclasses import replace

import numpy as np
import pytest
from . import panels as P


def test_substitution():
    normal = P.example(88, 20, "normal", "hard", "fixture")
    for v, a, b in (("raised", 0.050, 0), ("lowered", -0.035, 0), ("pitch", 0, 0.040)):
        case = P.example(88, 20, v, "hard", "fixture")
        assert case.appearance == v and case.physics == normal.physics
        m = normal.case.optical.mount
        photo = replace(
            normal.case.optical,
            mount=replace(m, vertical_m=m.vertical_m + a, pitch=m.pitch + b),
        )
        assert case.case == replace(normal.case, optical=photo)
    assert P.example(88, 20, "blind", "hard", "fixture").case.dropped == tuple(
        range(51)
    )
    assert len(P.example(88, 20, "gap", "hard", "fixture").case.dropped) == 8


def test_uniform_blocks(tmp_path):
    parts = [P.held(tmp_path, name) for name in P.ORDINARY]
    keys = [(x.case.seed, x.case.index) for rows, _ in parts for x in rows]
    assert len(set(keys)) == len(keys) == 768
    assert set(i for seed, i in keys) == set(range(768))
    assert len({s for s, i in keys}) == 1
    assert not set(P.PILOT).intersection(P.SEEDS)
    assert not set(P.SEEDS).intersection(P.cases.SEEDS)


def test_no_result_based_selection(monkeypatch, tmp_path):
    calls = []

    def population(root, block, pilot):
        calls.append((root, block, pilot))
        return (
            P.SEEDS[block],
            "same",
            {
                g: [(j, str(j)) for j in range(i * 4, i * 4 + 4)]
                for i, g in enumerate(P.screen.SETS)
            },
        )

    monkeypatch.setattr(P, "population", population)
    for view in P.VIEWS:
        rows, key = P.held(tmp_path, "test2-" + view)
        assert calls[-1] == (tmp_path, 2, False) and key == "same"
        assert [int(c.physics) for c in rows] == (
            [0, 1, 4, 5] if view in P.EXTRA else list(range(8))
        )
        assert all(c.case.index == int(c.physics) for c in rows)
    with pytest.raises(ValueError):
        P.held(tmp_path, "test3-normal")


def test_complete_small_archive(tmp_path):
    path = tmp_path / "0"
    P.episodes.build(path, seed=P.PILOT[0], split="compound", count=16)
    seed, identity, groups = P.population(tmp_path, 0, True)
    assert len(identity) == 64 and seed == P.PILOT[0]
    ids = [int(i) for rows in groups.values() for i, _ in rows]
    assert len(set(ids)) == len(ids) == 4 and np.max(ids) < 16
    assert P.population(tmp_path, 0, True) == (seed, identity, groups)
    with pytest.raises(ValueError):
        P.population(tmp_path, 0, False)
    with pytest.raises(ValueError):
        P.population(tmp_path, True, True)
