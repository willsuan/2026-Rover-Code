import os
from pathlib import Path

import numpy as np
import pytest

from .dataset import SOURCES, SETS, columns, inventory, load, partition, split, wrap


def test_chronological_group_boundaries():
    totals = np.zeros(5, int)
    for n, _ in SOURCES.values():
        a = partition(n)
        assert np.array_equal(a, np.repeat(a[::3], 3))
        for left, right in zip(SETS, SETS[1:]):
            last = np.flatnonzero(a == left)[-1]
            first = np.flatnonzero(a == right)[0]
            assert first - last == 7
        totals += [np.count_nonzero(a == key) for key in (*SETS, "purged")]
    assert list(totals) == [1740, 375, 348, 633, 108]
    with pytest.raises(ValueError):
        partition(301)


def test_unknown_table_rejected_before_buffer_access(tmp_path, monkeypatch):
    file = tmp_path / "test.pkl"
    file.write_bytes(b"not an accepted table")
    monkeypatch.setattr(
        "rover_world.dataset.genops", lambda raw: pytest.fail("unexpected parse")
    )
    with pytest.raises(ValueError, match="unrecognized DRIVE"):
        columns(file, "hd2_tile")


def test_wrapped_orientation():
    assert np.allclose(wrap(np.array([2 * np.pi, -4 * np.pi + 0.01])), [0, 0.01])


@pytest.mark.parametrize("name", SOURCES)
def test_public_tables_when_supplied(name):
    if not os.environ.get("DRIVE_TABLES"):
        pytest.skip("optional DRIVE logs")
    d = load(Path(os.environ["DRIVE_TABLES"]), name)
    assert sum(inventory(d)["overlapping_nonzero_command_pairs"].values()) == 0
    assert len(d.row) == SOURCES[name][0]
    assert d.path.shape[1:] == (41, 3)
    assert not np.shares_memory(d.query.initial, d.wheel)
    for part in split(d).values():
        assert np.allclose(part.query.initial, part.wheel[:, 0])
        assert np.all(part.row[::3] % 3 == 0)
        assert np.allclose(part.path[:, 0], 0)
