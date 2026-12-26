"""The compact table keeps failed requests and can be checked without a solver."""

import csv
from io import StringIO

import pytest

from . import ledger


def row(i):
    fields = dict.fromkeys(ledger.HEADER, "")
    fields.update(
        block="D",
        seed="983191",
        index=str(i),
        prior="miss",
        selected="arrival",
        candidate="strike",
        selected_end_m="0.06",
        candidate_end_m="0.26",
        candidate_hit_ms="1234",
    )
    for k in ledger.GATES:
        fields[k] = "selected" if k == "learned" else "candidate"
    return fields


def encode(rows):
    target = StringIO()
    writer = csv.DictWriter(target, fieldnames=ledger.HEADER, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return target.getvalue().encode("ascii")


def test_every_request_and_gate_choice_is_present():
    records = [row(0), row(1)]
    panel = {"D": (983191, 2)}
    actual = ledger.read(encode(records), panel)
    assert actual["D"] == records
    result = ledger.comparison(records, "learned", "candidate")
    assert result["gains"] == result["removed"] == 2
    assert result["difference"]["success"]["interval95"] == [1.0, 1.0]
    for bad in (
        records[:1],
        records[::-1],
        [row(0), row(0)],
        [row(0), dict(row(1), fallback="")],
    ):
        with pytest.raises(ValueError):
            ledger.read(encode(bad), panel)


def test_warning_times_and_changed_prefix_are_checked():
    case = dict(
        row(0),
        candidate_twist_ms="1000",
        candidate_stop_delay_0_hit_ms="-1",
        candidate_stop_delay_100_hit_ms="-1",
        candidate_stop_delay_200_hit_ms="1272",
        candidate_stop_delay_400_hit_ms="1234",
    )
    ledger.check_row(case)
    for bad in (
        dict(case, candidate_hit_ms="1235"),
        dict(case, candidate_twist_ms="1010"),
        dict(case, candidate_stop_delay_400_hit_ms="-1"),
        dict(case, candidate="decline"),
        dict(case, candidate_stop_delay_0_hit_ms=""),
        dict(case, selected_end_m="nan"),
    ):
        with pytest.raises(ValueError):
            ledger.check_row(bad)
    data = ledger.followup([case], "candidate")
    assert data["warnings"]["twist"]["timely"] == 1
    assert data["stops"]["delay_100"]["removed"] == 1
    assert data["stops"]["delay_200"]["strike"] == 1


def test_missing_confirmation_cannot_remove_a_success():
    clean = dict(row(0), selected_twist_ms="400")
    for k in ledger.STOPS[:-1]:
        clean[f"selected_stop_{k}_hit_ms"] = "-1"
    clean["selected_stop_delay_200_hit_ms"] = "1100"
    decline = dict(row(1), selected="decline", selected_end_m="")
    for e in (clean, decline):
        ledger.check_row(e)
    data = ledger.followup([clean, decline], "selected")
    assert data["departures"] == data["unstruck"] == 1
    assert data["warnings"]["twist"]["nuisance_on_success"] == 1
    assert data["stops"]["delay_200"]["added"] == 1
    assert data["stops"]["delay_200"]["lost"] == 1
    assert data["stops"]["confirmed"]["success"] == 1
