"""Keep the wide check paired to the original estimates."""

import numpy as np
import pytest
from . import wide_replay as replay


def motions():
    predicts = {k: [0.0, 0.0] for k in replay.stress.METHODS}
    case = dict(
        truth=[0.0, 0.0],
        estimates=predicts,
        error={k: 0.0 for k in predicts},
        reason="inside",
    )
    reference = {k: np.zeros((2, 2)) for k in ("truth", "prior", "local", "selected")}
    return case, reference


@pytest.mark.parametrize("field", ["truth", "prior", "local", "selected"])
def test_originals_remain_paired(field):
    case, reference = motions()
    assert max(replay.check(case, reference, 0).values()) == 0.0
    reference[field][1, 0] += 0.001
    with pytest.raises(ValueError, match=field):
        replay.check(case, reference, 1)


def test_cannot_change_position_after_uncertain_match():
    case, reference = motions()
    case["reason"] = "uncertain"
    case["estimates"]["checked"][0] = 0.001
    case["error"]["checked"] = 0.001
    with pytest.raises(ValueError, match="after refusal"):
        replay.check(case, reference, 0)
