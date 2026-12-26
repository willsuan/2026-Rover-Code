"""Check the public numbers without a local camera or any image archive."""

import csv
from pathlib import Path
from shutil import copyfile

import pytest

from . import audit_tables

HERE = Path(__file__).parent


def test_public_measurements_match_between_tables(tmp_path):
    expected = audit_tables.check(HERE)
    assert len(expected) == 12
    for name in ("transitions", "windows", "sensitivity", "treatments"):
        file = name + ".csv"
        copyfile(HERE / file, tmp_path / file)
    source = tmp_path / "sensitivity.csv"
    with source.open(newline="") as f:
        rows = list(csv.DictReader(f))
    original = rows[0]["within_100_mm"]

    def rewrite():
        with source.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    rows[0]["within_100_mm"] = str(int(original) + 1)
    rewrite()
    with pytest.raises(ValueError, match="second 10 m"):
        audit_tables.check(tmp_path)
    rows[0]["within_100_mm"] = original
    rows[0]["within_50_mm"] = str(int(rows[0]["possible"]) + 1)
    rewrite()
    with pytest.raises(ValueError, match="threshold"):
        audit_tables.check(tmp_path)
    rows.append(rows[0])
    rewrite()
    with pytest.raises(ValueError, match="duplicate"):
        audit_tables.check(tmp_path)
    rows.pop()
    rows.pop()
    rewrite()
    with pytest.raises(ValueError, match="missing"):
        audit_tables.check(tmp_path)
