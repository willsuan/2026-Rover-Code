"""Tests use numeric toy data and the public record list, without any download."""

import numpy as np
import pytest

from tools.science_review.mixture_study import challenge as c


def test_provenance_exclusions_and_no_duplicate_ids():
    rows = c.cases()
    assert len(rows) == 48
    assert sum(r["status"] == "physical" for r in rows) == 15
    assert sum(r["status"] == "natural" for r in rows) == 9
    areal = {r["id"] for r in rows if r["status"] == "areal"}
    assert areal == {f"AMX{i}" for i in range(1, 25) if i not in (12, 22)}
    assert all(r["description"].startswith("https://pubs.usgs.gov/") for r in rows)
    assert all(r["sensor"] in ("ASDFR", "BECK") for r in rows)


def test_archive_identity_before_read(tmp_path):
    p = tmp_path / "other.zip"
    p.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="original"):
        c.load(p, c.cases())


def test_relative_exclusions_use_identifiers_and_include_preparations():
    titles = [
        "Calcite_GDS304_75-150um",
        "Clinochlore_Fe_GDS157.b",
        "Epidote_GDS301_75-150um",
        "Chlorite_HS179.2B",
        "Other_GDS1570",
    ]
    refs = [c.Reference(i, name.split("_")[0], name, np.ones(5)) for i, name in enumerate(titles)]
    group = [r for r in c.cases() if r["sensor"] == "ASDFR"]
    assert [r.record for r in c.without_relatives(refs, group)] == [3, 4]


def test_three_positive_components_and_no_duplicate_label():
    matrix = np.eye(5)
    labels = np.array(["A", "A", "B", "C", "D"])
    query = np.array([0.7, 0.5, 0.4, 0.2, 0])
    assert c.distinct(matrix, labels, query) == ["A", "B", "C"]
    assert c.pursuit(matrix, labels, query) == ["A", "B", "C"]
    assert c.pursuit(matrix, labels, matrix[4]) == ["D"]
    assert c.pursuit(matrix, labels, -query) == []


def test_nonnegative_refit_removes_negative_term():
    # Unconstrained solution [1,-1] would give an exact but inadmissible fit.
    basis = np.array([[1.0, 0.0], [1.0, 1.0]])
    np.testing.assert_allclose(c.nonnegative_fit(basis, np.array([1.0, 0.0])), [0.5, 0])
    with pytest.raises(ValueError):
        c.nonnegative_fit(np.eye(4), np.ones(4))


def toy_inputs():
    x = np.arange(420.0, 780.5, 0.5)
    y = np.stack([0.6 + 0.1 * np.sin(x / k) for k in (9, 15, 21, 33)])
    labels = np.array(["A", "B", "C", "D"])
    return x, y, labels


def test_scale_invariance_and_local_features_ignore_flat_offset():
    x, y, labels = toy_inputs()
    query = 0.6 * y[0] + 0.4 * y[2]
    n, result = c.predict(x, y, labels, query, "visible")
    assert n == len(x)
    assert result["local_pursuit"] == ["A", "C"]
    assert c.predict(x, y, labels, query * 1.5, "visible")[1] == result
    _, offset = c.predict(x, y, labels, query + 0.25, "visible")
    assert offset["local_pursuit"] == result["local_pursuit"]


def test_visible_cannot_use_longer_wavelengths():
    x, y, labels = toy_inputs()
    query = y[0] + 0.2 * y[2]
    before = c.predict(x, y, labels, query, "visible")
    x2 = np.r_[x, 1500.0, 1900.0]
    y2 = np.column_stack((y, [1, 2, 3, 4], [41, 42, 43, 44]))
    assert c.predict(x2, y2, labels, np.r_[query, 43, 9], "visible") == before


@pytest.mark.parametrize("invalid", [-1.23e34, np.nan, np.inf, 0.0])
def test_missing_channels_are_masked_without_extrapolation(invalid):
    x, y, labels = toy_inputs()
    query = y[1].copy()
    query[:1] = invalid
    n, result = c.predict(x, y, labels, query, "visible")
    assert n == len(x) - 1 and result["angle"][0] == "B"
    query[:20] = invalid
    _, result = c.predict(x, y, labels, query, "visible")
    assert all(not suggestions for suggestions in result.values())


def test_sparse_axis_and_constant_local_signal_withhold_candidates():
    x, y, labels = toy_inputs()
    sparse = (x < 500) | (x > 540)
    _, result = c.predict(x[sparse], y[:, sparse], labels, y[1, sparse], "visible")
    assert all(not s for s in result.values())
    _, result = c.predict(x, y, labels, np.ones_like(x), "visible")
    assert result["angle"] and not result["local_angle"] and not result["local_pursuit"]


def test_absences_refusals_and_four_components_stay_in_denominator():
    rows = [
        dict(labels=["A", "B"], angle=[]),
        dict(labels=["A", "B", "C", "missing"], angle=["C", "B", "A"]),
        dict(labels=["B", "C"], angle=["B", "C", "D"]),
    ]
    assert c.measure(rows, "angle") == {
        "hits": 5,
        "needed": 8,
        "proposed": 6,
        "covered": 1,
        "answered": 2,
    }
