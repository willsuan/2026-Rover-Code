"""The contact witness and each source observation have separate roles."""

from __future__ import annotations
from collections import Counter
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
from grip_depth import active, placement
from . import archive as A, score as S, policy as P, trial as T, recording as R


def test_sampling():
    ids = set()
    n = {}
    for k in A.PARTS:
        sample = tuple(A.jobs(k, False))
        n[k] = len(sample)
        assert not ids.intersection([v.seed for v in sample])
        ids.update(v.seed for v in sample)
        assert len(set(Counter(v.style for v in sample).values())) == 1
        for item in sample:
            if item.case in T.SHIFTS:
                a = item.obstacles()[0]
                assert 0.005 <= min(a[2:]) and max(a[2:]) <= 0.04
    assert len(ids) == 2160 + 576 + 2304
    assert sum(n[k] for k in A.WRONG) == 2304
    assert not ids.intersection(v.seed for k in A.PARTS for v in A.jobs(k, True))


def test_no_mechanical_action_on_unapproved_proposal():
    item = T.Scene(1, "empty", "clear", "rod")
    first = P.Inspection(
        5, active.Choice(None, "identity"), None, "identity", "identity"
    )
    refused = P.Inspection(
        9, active.Choice(True, "observed"), None, "unstable", "clearance"
    )
    out = T.score(item, {"no": first, "false": refused})
    assert out["false"]["wrong_tool"]
    assert not out["false"]["mechanical"] and not out["false"]["proposed"]
    assert not out["no"]["wrong_tool"]
    with pytest.raises(ValueError):
        T.simulate(item, None, placement.Landing(True, (0.0, 0.0), 0, 1))
    assert R.describe(refused)["proposal"] is None


def test_cluster_can_veto_without_filling_missing_depth(monkeypatch):
    pick = SimpleNamespace(chosen=SimpleNamespace(angle=0.0, point=(0.5, 0.083, 0.2)))
    c = active.Choice(pick, "observed")
    a = P.Inspection(
        5, active.Choice(None, "clearance"), None, "clearance", "clearance"
    )
    decision = P.Inspection(
        9, c, placement.Landing(True, (0.0, 0.0), 0, 1), "observed", "observed"
    )
    cloud = np.array([[x, 0.034, 0.022] for x in (-0.002, 0.0, 0.002, 0.004)])
    monkeypatch.setattr(P.clearance, "cloud", lambda x: cloud)
    monkeypatch.setattr(P, "aligned", lambda a, b: True)
    d = P.finish(a, 0.4, None, lambda: (None, decision))
    assert not d.proposed and d.prior_cluster == 4
    assert d.reason == "earlier_obstacle" and R.describe(d)["proposal"] is None
    cloud[:, 2] = 0.0
    b = P.finish(a, 0.4, None, lambda: (None, decision))
    assert b.prior_cluster == 0 and b.proposed
    monkeypatch.setattr(P, "aligned", lambda a, b: False)
    assert P.finish(a, 0.4, None, lambda: (None, decision)).reason == "unstable"


def test_failed_check_keeps_full_denominator():
    failure = dict(
        frames=5,
        proposed=False,
        selected=False,
        verified=False,
        mechanical=False,
        unintended_contact=False,
        wrong_tool=False,
        visible=None,
        outcome="clearance",
    )
    row = {k: deepcopy(failure) for k in P.POLICIES}
    row["adaptive"].update(
        proposed=True,
        selected=True,
        verified=True,
        mechanical=True,
        physical="verified",
        witness="verified",
        visible=True,
        error_m=0.01,
        peak_n=9.0,
        load_nm=0.2,
    )
    assert S.paired([row, row], "adaptive")["mean"] == 1.0
    other = deepcopy(row)
    other["adaptive"] = failure
    assert S.paired([row, other], "adaptive")["mean"] == 0.5
    assert S.summary([row, other])["methods"]["adaptive"]["abstained"] == 1
    doc = dict(outcomes=row, scene={"label": "pick"}, missing=0.0)
    a = A.vector(doc)
    A.validate({"status": a[None]}, 1)
    with pytest.raises(ValueError):
        A.validate({"status": a[None]}, 2)
    row["adaptive"]["unintended_contact"] = True
    with pytest.raises(ValueError):
        A.vector(doc)
