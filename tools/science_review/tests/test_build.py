"""Offline compilation with synthetic checks and optional real asset checks."""

import json
import os
from pathlib import Path
import re
import shutil
import sqlite3

import pytest

from tools.science_review import build


def load(html):
    page = html.read_text(encoding="utf8")
    embedded = re.search(r'<script id="assets" type="application/json">(.*?)</script>', page)
    assert embedded and "<" not in embedded[1]
    assert "connect-src 'none'" in page and "form-action 'none'" in page
    assert "<script src=" not in page and '<link rel="stylesheet"' not in page
    return json.loads(embedded[1])


def test_default_no_database_build_and_empty_workspace(tmp_path):
    html = tmp_path / "standalone.html"
    build.build(html)
    assert set(load(html)) == {"soil", "soilModels"}
    previous = html.read_bytes()
    build.build(html)
    assert html.read_bytes() == previous
    build.build(html, soil=False)
    assert load(html) == {}


def test_reject_bad_schema_duplicate_keys_or_output_name(tmp_path):
    dst = tmp_path / "test.html"
    src = tmp_path / "bad.json"
    for body, reason in [('{"a":1,"a":2}', "duplicate"), ('{"a":1}', "Expected")]:
        src.write_text(body)
        with pytest.raises(ValueError, match=reason):
            build.build(dst, minerals=src)
    assert not dst.exists()
    with pytest.raises(ValueError, match="generated HTML"):
        build.build(src)
    with pytest.raises(ValueError, match="generated HTML"):
        build.build(build.HERE / "index.html")


INPUTS = {
    "catalog": "ROVER_CATALOG",
    "minerals": "ROVER_MINERAL_EXAMPLES",
    "absorbance": "ROVER_HARVEY_EXAMPLES",
    "water": "ROVER_WATER_EXAMPLES",
    "streams": "ROVER_STREAM_EXAMPLES",
}


@pytest.fixture
def sources():
    if not all(os.getenv(e) for e in INPUTS.values()):
        pytest.skip("Set all five public export variables to check the full build")
    return {k: Path(os.environ[e]) for k, e in INPUTS.items()}


def test_complete_build_contains_original_data_but_no_lookup_predictions(tmp_path, sources):
    html = tmp_path / "standalone.html"
    build.build(html, **sources)
    data = load(html)
    entries = data["library"]["records"]
    assert len(entries) == 190
    assert sum(len(t["values"]) for t in entries.values()) == 58830
    assert len(data["minerals"]["cases"]) == 526
    for sid, item in data["minerals"]["traces"].items():
        assert item["values"] == entries[sid]["values"]
    for name in ("full", "visible"):
        block = data["absorbance"][name]
        assert len(block["cases"]) == 30
        assert all("predictions" not in ex for ex in block["cases"])
        assert len(block["models"]) == 5
        for ex in block["cases"]:
            full = entries[ex["id"]]["values"]
            axis = data["library"]["sources"]["absorbance"]["axis"]
            subset = full if name == "full" else [v for x, v in zip(axis, full) if 420 <= x <= 780]
            assert ex["absorbance"] == subset
    assert len(data["water"]["points"]["runoff"]) == 665
    assert len(data["water"]["points"]["porewater"]) == 319
    comparisons = data["streams"]
    assert comparisons["followup"]["splits"]["new_brook_2024"]["results"]["All"]["n"] == 36
    coast = comparisons["external"]
    assert (
        coast["groups"]["All"]["n"]
        == coast["external"]["n"] - coast["external"]["missing_doc"]
        == 234
    )
    assert coast["training"]["n"] == 72
    assert coast["groups"]["All"]["models"]["uv254"]["rmse"] < 0.672
    streams = comparisons["observations"]["rows"]
    assert len(streams) == 96 and sum(len(r["values"]) for r in streams) == 43296
    assert all(set(r) == {"station", "date", "lab", "values"} for r in streams)


@pytest.mark.parametrize("key", list(INPUTS))
def test_compilation_refuses_changed_source_rows(tmp_path, sources, key):
    bad = tmp_path / "changed"
    if key == "catalog":
        shutil.copyfile(sources[key], bad)
        db = sqlite3.connect(bad)
        try:
            db.execute("UPDATE readings SET value=0.12345 WHERE sample_id='row-27' AND channel=0")
            db.commit()
        finally:
            db.close()
    else:
        data = json.loads(sources[key].read_bytes())
        if key == "minerals":
            data["cases"][0]["actual"] = "different"
        elif key == "streams":
            data["rows"][0]["values"][4] += 0.1
        elif key == "water":
            data["runoff"][0]["uv"] += 0.1
        else:
            data["full"]["cases"][0]["absorbance"][50] += 0.1
        bad.write_text(json.dumps(data))
    html = tmp_path / "review.html"
    sources[key] = bad
    with pytest.raises(ValueError):
        build.build(html, **sources)
    assert not html.exists()
