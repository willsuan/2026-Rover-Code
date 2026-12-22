import copy

import numpy as np
import pytest

from . import devon, section
from .audit import digest, score
from .review import check
from .test_audit import step


def parent():
    first, last = devon.SEQUENCES[21]
    rows = []
    for i in range(last - first):
        ok = i not in (0, 851, 852)
        r = step(first + i, ok)
        if not ok:
            r["delta_us"] = 5600000
            r["methods"]["a"]["reason"] = "capture_gap"
        r["methods"]["stereo"] = r["methods"].pop("a")
        rows.append(r)
    xyz = np.zeros((len(rows) + 1, 3))
    xyz[:, 2] = np.arange(len(xyz))
    return dict(
        scope="devon-island-stereo-increments",
        sequence=21,
        initial_frame=first,
        final_frame=last,
        initial_rotation=np.eye(3).tolist(),
        source=devon.SITE,
        files={k: devon.HASHES[k] for k in ("rover-traverse-logs.zip", devon.name(21))},
        rows=rows,
        decision_digest=digest(rows),
        scores=dict(stereo=score(rows, np.eye(3), xyz, "stereo")),
        gps_relative_enu=xyz.tolist(),
        distance_m=float(last - first),
    )


def test_no_complete_score_across_gaps(monkeypatch):
    d = parent()
    times = np.cumsum([0] + [r["delta_us"] for r in d["rows"]]).tolist()
    monkeypatch.setattr(devon, "times", lambda *a: times)
    monkeypatch.setattr(section, "observations", lambda *a: [])
    monkeypatch.setattr(
        section, "reference", lambda *a: (np.eye(3), np.array(d["gps_relative_enu"]))
    )
    monkeypatch.setattr(
        section,
        "register",
        lambda *a: (
            np.eye(3),
            dict(
                candidates=100,
                inliers=90,
                cells=10,
                p95_px=0.1,
                relative_rotation=np.eye(3).tolist(),
            ),
        ),
    )
    child = section.section(None, d)
    result = check(d, child)
    assert result["parent"]["stereo"]["end_error_m"] is None
    assert result["derived"]["tilt"]["end_error_m"] == pytest.approx(0.0)
    assert result["gaps"] == [0, 851, 852]
    assert len(child["rows"]) == 850
    child["orientation_only"]["inliers"] = 30
    with pytest.raises(ValueError, match="orientation_support"):
        check(d, child)
    child["orientation_only"]["inliers"] = 90
    child["excluded"][0]["gap_us"] -= 1
    with pytest.raises(ValueError, match="score_mismatch"):
        check(d, child)


def test_changing_interval_or_result_invalidates_audit():
    d = parent()
    trial = copy.deepcopy(d)
    trial["rows"][0]["methods"]["stereo"]["accepted"] = True
    trial["decision_digest"] = digest(trial["rows"])
    with pytest.raises(ValueError, match="capture_gap"):
        check(trial)
    d["scores"]["stereo"]["end_error_m"] = 0.0
    with pytest.raises(ValueError, match="score_mismatch"):
        check(d)
    d["rows"][2]["tracks"] += 1
    with pytest.raises(ValueError, match="decisions_changed"):
        check(d)
