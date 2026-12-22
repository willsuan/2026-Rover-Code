"""Keep rejected post look-alikes in the regression suite."""

import pytest
from contrast_trials import setup, summarize, CASES


@pytest.mark.parametrize("seed", [692363, 692404, 692429, 692468, 692478, 692497])
def test_exposure_does_not_hide_a_conflicting_post_or_scale(seed):
    rows = setup(seed)
    assert [r["case"] for r in rows] == list(CASES)
    assert summarize(rows)["wrong"] == 0
    assert rows[0]["border"]["accepted"] or rows[1]["border"]["accepted"]
    assert not any(r["border"]["accepted"] for r in rows[2:])
