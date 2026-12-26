import pytest
from .usage import describe


def sample():
    active = dict(
        usable=True, times=dict(original=[21, 24], cold=[17, 21], warm=[4, 5])
    )
    return [
        dict(preparation=None, cases={}),
        dict(preparation=[10, 11], cases=dict(moved=active, missing_moved=active)),
        dict(preparation=[12, 14], cases={}),
    ]


def test_charge_unused_source_once_per_observed_request():
    table = describe(sample(), "moved")
    assert table["windows"] == 2
    assert table["compared"] == 1 and table["usable"] == 1
    assert table["cpu_ms"] == dict(original=10.5, cold=8.5, warm=2.0, charged=13.0)
    assert describe(sample(), "nominal")["cpu_ms"]["charged"] == 11.0


def test_no_preparation_for_missing_history():
    assert describe(sample(), "missing_moved")["cpu_ms"]["charged"] == 2.0
    with pytest.raises(ValueError):
        describe([], "nominal")
    with pytest.raises(ValueError):
        describe(sample(), "extra")
