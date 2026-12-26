"""No distance sensitivity may move an original label or drop an assigned request."""

from xml.etree import ElementTree

import pytest
from rover_replay.records import parse

from . import boundaries as B


def item(mm=50.0, **kwargs):
    row = dict(
        declined=False,
        strike=False,
        held_after_start=False,
        unsettled=False,
        end_m=mm / 1000,
        end_yaw_rad=0.08,
    )
    row.update(kwargs)
    row["success"] = mm <= 80 and not (
        row["declined"]
        or row["strike"]
        or row["held_after_start"]
        or row["unsettled"]
        or row["end_yaw_rad"] > 0.08
    )
    return row


def test_order_does_not_count_an_inhibited_strike_twice():
    assert B.stage(item(112, declined=True)) == "refused"
    assert (
        B.stage(item(110, strike=True, held_after_start=True, unsettled=True))
        == "strike"
    )
    assert B.stage(item(70, held_after_start=True)) == "hold"
    assert B.stage(item(110, unsettled=True, end_yaw_rad=0.15)) == "settling"
    assert B.stage(item(90, end_yaw_rad=0.15)) == "heading"
    assert B.stage(item(80.000001)) == "distance"
    assert B.stage(item(80)) == "arrival"
    with pytest.raises(ValueError, match="arrival"):
        B.stage(dict(item(70), success=False))


def test_stability_uses_both_endpoints_and_protects_rounding():
    rows = [
        dict(a=item(45), b=item(105)),
        dict(a=item(60), b=item(101)),
        dict(a=item(50), b=item(100)),
        dict(a=item(60.8), b=item(40, unsettled=True)),
        dict(a=item(73), b=item(88)),
        dict(a=item(55), b=item(51, end_yaw_rad=0.12)),
        dict(a=item(80.0001), b=item(80)),
        dict(a=item(90, declined=True), b=item(90, declined=True)),
    ]
    report = B.summary(rows, ("a", "b"), curves=True)
    gains = report["contrasts"]["b"]["gains"]
    assert (
        gains["n"] == 6
        and gains["same_winner_lower"] == 2
        and gains["same_winner_upper"] == 4
    )
    assert gains["failures"]["distance"] == 4
    for name in ("a", "b"):
        z = report["policies"][name]
        assert sum(z[k] for k in B.KEYS) == len(rows)
        i = B.RADII.index(80)
        assert z["lower"][i] == z["upper"][i] == z["arrival"]


@pytest.mark.parametrize("study", ["position", "velocity"])
def test_released_sensitivity_uses_the_whole_assigned_set(study):
    folder = B.STUDIES[study][0].HERE
    B.release(study)
    primary = parse((folder / B.JSON).read_bytes())["primary"]
    svg = ElementTree.fromstring((folder / B.SVG).read_bytes())
    assert svg.tag.endswith("svg")
    assert str(primary["requests"]) in "".join(svg.itertext())
    for z in primary["policies"].values():
        assert sum(z[k] for k in B.KEYS) == primary["requests"]
        assert z["lower"] == sorted(z["lower"])
        assert z["upper"] == sorted(z["upper"])
        assert all(a <= b for a, b in zip(z["lower"], z["upper"], strict=True))
