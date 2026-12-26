"""The independent check uses only fixtures and contains no cart data."""

import numpy as np
import pytest

from ..trails import measure
from . import score, sensitivity


def records():
    # Both translation and rotation matter. A direct sum of position
    # increments or a transform in the wrong direction will fail this case.
    rows = [dict(accepted=False, transform=None)]
    for t in range(1, 151):
        angle = 0.07 * np.sin(t * 0.23)
        c, s = np.cos(angle), np.sin(angle)
        transform = np.array(
            [[c, -s, 0, 0.35], [s, c, 0, 0.05], [0, 0, 1, 0.001], [0, 0, 0, 1]]
        )
        rows.append(dict(accepted=True, transform=transform.tolist()))
    return rows


def test_window_products_match_composed_world_positions_across_resets():
    rows = records()
    gps = measure.Chain.from_rows(rows).xyz
    travel, end, actual = sensitivity.windows(gps)
    assert np.all(travel[end] - travel[: len(end)] >= 10 - 1.0e-12)
    np.testing.assert_allclose(
        sensitivity.difference(rows, end, actual), 0, rtol=0, atol=1e-12
    )
    assert len(sensitivity.non_overlapping(travel, end, 0)) == 5
    for offset in sensitivity.OFFSETS_M:
        subset = sensitivity.non_overlapping(travel, end, offset)
        assert travel[subset[0]] >= offset
        np.testing.assert_array_equal(subset[1:], end[subset[:-1]])
    rows[61] = dict(accepted=False, transform=None)
    for row in rows[80:]:
        row["transform"][0][3] += 0.005
    errors = sensitivity.difference(rows, end, actual)
    invalid = (np.arange(len(end)) < 61) & (end >= 61)
    np.testing.assert_array_equal(np.isnan(errors), invalid)
    chain = measure.Chain.from_rows(rows)
    values = score.distance_panel(gps, dict(raw=chain, adaptive=chain), 10)
    expected = values["readers"]["adaptive"]
    sensitivity.validate(errors, expected)
    with pytest.raises(ValueError, match="counts"):
        sensitivity.validate(errors, dict(expected, success=expected["success"] - 1))
    with pytest.raises(ValueError, match="percentiles"):
        sensitivity.validate(
            errors,
            dict(expected, supported_m=dict(expected["supported_m"], median=1.0)),
        )
    with pytest.raises(ValueError, match="bounds"):
        sensitivity.difference(rows, end[:0], actual[:0])


def test_success_boundaries_and_unsupported_penalty():
    e = np.array([-0.05, 0.08, 0.10, -0.12, 0.3, np.nan])
    result = sensitivity.statistics(e, {0: np.array([0, 2, 5])})
    assert result["possible"] == 6 and result["supported"] == 5
    assert result["within_50_mm"] == 1 and result["within_100_mm"] == 3
    assert result["within_200_mm"] == 4 and result["offset_0m_within_100_mm"] == 2
    assert result["capped_mean_mm"] == round((50 + 80 + 100 + 120 + 250 + 250) / 6, 3)
    sensitivity.validate(
        np.full(4, np.nan), dict(supported=0, success=0, supported_m=None)
    )


def test_heading_has_no_launch_reference_after_an_early_gap():
    rows = records()
    full = measure.Chain.from_rows(rows)
    gps = full.xyz
    rows[1] = dict(accepted=False, transform=None)
    interrupted = measure.Chain.from_rows(rows)
    travel, _, _ = sensitivity.windows(gps)
    report = sensitivity.angles(
        dict(raw=full, adaptive=interrupted), travel, gps, np.eye(3)
    )
    assert report["raw"]["bearing_paired"] == 0
    assert report["adaptive"]["bearing_p95_degrees"] == ""
    assert report["raw"]["bend_paired"] > 0
    assert report["adaptive"]["bend_p95_degrees"] == 0


def test_changes_use_adaptive_groups_for_all_readers_including_failures():
    from . import reader, treatments

    states = [
        "original",
        "original",
        "detail",
        "detail",
        "local",
        "unusable",
        "local",
        "original",
    ]

    def observation(n):
        return dict(supported=n, accepted=bool(n), recovery=int(n < 30))

    def sequence(counts):
        return dict(
            states=["original"] * 8, observations=list(map(observation, counts))
        )

    records = {m: sequence([0, 20, 0, 45, 35, 0, 0, 29]) for m in reader.METHODS}
    records["adaptive"] = sequence([0, 20, 10, 43, 0, 0, 0, 75]) | dict(states=states)
    report = {(r["reader"], r["treatment"]): r for r in treatments.panel(records)}
    for m in reader.METHODS:
        assert [report[m, key]["intervals"] for key in treatments.GROUPS] == [
            1,
            1,
            3,
            2,
        ]
    change = report["adaptive", "changed"]
    assert change["accepted"] == 2
    assert change["support_p10"] == 2 and change["support_median"] == 10
    assert change["attempts"] == 2
    assert change["gained_over_raw"] == change["lost_from_raw"] == 1
    assert report["raw", "unusable"]["support_median"] == 0
    assert report["raw", "changed"]["support_median"] == 29
    records["adaptive"]["states"] = ["original"] * 8
    assert all(
        r["support_p10"] == ""
        for r in treatments.panel(records)
        if r["treatment"] != "unchanged"
    )
    records["raw"]["observations"].pop()
    with pytest.raises(ValueError, match="clocks"):
        list(treatments.panel(records))
    records["adaptive"]["states"][0] = "clahe"
    with pytest.raises(ValueError, match="history"):
        list(treatments.panel(records))


def test_tiny_rotation_defects_are_visible_and_never_change_the_tolerance():
    rows = records()
    gps = measure.Chain.from_rows(rows).xyz
    _, end, actual = sensitivity.windows(gps)
    for i, row in enumerate(rows[1:], 1):
        matrix = np.array(row["transform"])
        matrix[:3, :3] *= 1.0 + 1.0e-10
        row["transform"] = matrix.tolist()
    chain = measure.Chain.from_rows(rows)
    panel = score.distance_panel(gps, dict(raw=chain, adaptive=chain), 10)
    reference = panel["readers"]["raw"]
    signed, vectors = sensitivity.compose(rows, end, actual)
    with pytest.raises(ValueError, match="percentiles"):
        sensitivity.validate(signed, reference)
    stored = sensitivity.validate(signed, reference, retain_failure=True)
    assert stored["stats_within_1nm"] == 0 and stored["max_gap_nm"] > 1
    with pytest.raises(ValueError, match="counts"):
        sensitivity.validate(signed, dict(reference, success=0), retain_failure=True)
    checked = sensitivity.rotation_diagnostic(rows, end, signed, vectors)
    assert checked["max_global_gap_nm"] > 1
    assert checked["max_with_start_rotation_nm"] < 0.001
    assert float(checked["rotation_defect"]) > 1e-9
    signed[0] = np.nan
    with pytest.raises(ValueError, match="masks"):
        sensitivity.rotation_diagnostic(rows, end, signed, vectors)


def test_coverage_decomposition_preserves_both_directions():
    raw = np.array([np.nan, np.nan, 0.2, 0.06, 0.02, 0.04])
    adaptive = np.array([-0.08, 0.12, 0.04, -0.16, 0.03, np.nan])
    assert sensitivity.coverage(raw, adaptive) == dict(
        common=3,
        raw_common_good=2,
        adaptive_common_good=2,
        gained_common=1,
        lost_common=1,
        restored=2,
        restored_good=1,
        lost_good_to_gap=1,
    )
