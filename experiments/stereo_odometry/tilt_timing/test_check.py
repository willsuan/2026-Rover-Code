"""Public tables alone can identify a changed prior control or a height mismatch."""

from pathlib import Path

import pytest

from . import check


def test_public_measurements_and_previous_control(tmp_path):
    folder = Path(__file__).parent
    current = folder / "comparisons.csv"
    previous = folder.parent / "direction_faults" / "comparisons.csv"
    assert len(check.check(current, previous)) == 1632
    script = current.read_text()
    changed = tmp_path / "changed.csv"
    changed.write_text(script.replace("5.76526703,", "0.0,", 1))
    with pytest.raises(ValueError, match="inconsistent"):
        check.check(changed, previous)
    changed.write_text("\n".join(script.splitlines()[:-1]))
    with pytest.raises(ValueError, match="all cases"):
        check.check(changed, previous)
