"""Separate test and answer data need disjoint, unit-preserving exports."""

import csv
import json
from pathlib import Path
import os
import re

import pytest

from tools.science_review.reader_study import build as b


@pytest.fixture
def files():
    if not (os.getenv("ROVER_STREAM_EXAMPLES") and os.getenv("ROVER_STREAM_PREDICTIONS")):
        pytest.skip("Set both stream export paths")
    return Path(os.environ["ROVER_STREAM_EXAMPLES"]), Path(os.environ["ROVER_STREAM_PREDICTIONS"])


def inputs(html):
    assert "connect-src 'none'" in html and "<script src=" not in html and "file://" not in html
    blob = re.search(r'<script type="application/json" id="inputs">(.*?)</script>', html)
    return json.loads(blob.group(1))


def test_separate_blind_forms_and_truth_without_prediction_files(files, tmp_path):
    b.build(*files, tmp_path)
    assert {p.name for p in tmp_path.glob("*")} == {"Reader-A.html", "Reader-B.html", "Score.html"}
    key = inputs((tmp_path / "Score.html").read_text(encoding="utf8"))
    assert set(key["forms"]) == {"A", "B"}
    for code in "AB":
        text = (tmp_path / f"Reader-{code}.html").read_text(encoding="utf8")
        one = inputs(text)
        assert list(one["forms"]) == [code]
        assert "2025-" not in text
        assert "2024-" not in text
        assert "Upper Arthur" not in text and "Nelson" not in text
        cases = one["forms"][code]["cases"]
        assert set(cases) == set(key["forms"][code]["cases"]) == set(one["expected"])
        assert all(set(x) == {"stratum", "values"} for x in cases.values())
        assert all(set(x) == {"lab", "values"} for x in one["forms"][code]["references"])
        assert all("values" not in x for x in key["forms"][code]["cases"].values())
    with pytest.raises(FileExistsError):
        b.build(*files, tmp_path)


def test_blind_sets_use_only_the_correct_training_bank_and_each_target_once(files):
    forms, guide = b.assemble(*files)
    original, scores = b.read(*files)
    seen = set()
    for name, form in forms.items():
        truth = guide[name]["cases"]
        assert len(truth) == (16 if name == "A" else 8)
        reference = {tuple(r["values"]): r["lab"] for r in form["references"]}
        assert reference == {
            tuple(row["values"]): row["lab"]
            for (s, d), row in original.items()
            if s not in b.SETS[name] and d < "2025-01-01"
        }
        for case, r in form["cases"].items():
            assert tuple(r["values"]) not in reference
            ref = truth[case]
            key = ref["station"], ref["date"]
            assert key not in seen
            seen.add(key)
            assert ref["lab"] == original[key]["lab"] and r["values"] == original[key]["values"]
            assert ref["station"] in b.SETS[name]
            assert ref["pls"] == scores[key][0]
            assert ref["uv"] == scores[key][1]
    assert seen == set(scores) and len(seen) == 24


@pytest.mark.parametrize(
    "edit", ["wrong lab", "wrong estimate", "duplicate", "truncated", "altered wavelength"]
)
def test_reject_drift_and_wrong_joins(files, tmp_path, edit):
    src, p = files
    if edit == "altered wavelength":
        raw = json.loads(src.read_bytes())
        raw["axis_nm"][0] = 251
        src = tmp_path / "obs.json"
        src.write_text(json.dumps(raw))
    else:
        with p.open(newline="") as f:
            rows = list(csv.reader(f))
        if edit == "wrong lab":
            rows[1][3] = "1"
        if edit == "wrong estimate":
            rows[1][rows[0].index("pls2")] = "2"
        if edit == "duplicate":
            rows.append(rows[1])
        if edit == "truncated":
            rows.pop(1)
        p = tmp_path / "bad.csv"
        with p.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
    with pytest.raises(ValueError):
        b.assemble(src, p)
