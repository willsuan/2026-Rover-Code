"""A display must distinguish a sampled search from a pre-search refusal."""

import numpy as np
import pytest

from corridor_study import paths
from . import model, planner
from .test_planner import example, weights

pytest.importorskip("drive_review")
pytest.importorskip("_swept_clearance")
from . import replay


def test_fan_includes_exact_winner_and_preserves_no_search_case():
    frame, prediction = example()
    prediction.risk[30:36, 12:18] = 1
    route = paths.Route(3.0, 0.0, 0.0)
    measured = np.array([0.005, -0.01, 0.003])
    bank = weights()
    result = planner.select(route, measured, frame, prediction, bank, native=False)
    data = replay.alternatives(route, measured, result, bank)
    assert data["searched"] and data["total"] == result.proposal.candidates
    assert 1 < len(data["curves"]) <= 48
    winners = [c for c in data["curves"] if c["chosen"]]
    assert len(winners) == 1
    assert tuple(winners[0]["knots"]) == result.proposal.knots
    assert len(winners[0]["poses"]) == (model.SAMPLES + 1) // 2
    prediction.risk[30:36, 38:45] = 1
    blocked = planner.select(route, measured, frame, prediction, bank, native=False)
    data = replay.alternatives(route, measured, blocked, bank)
    assert blocked.proposal.held
    assert not data["curves"] and not data["searched"]
