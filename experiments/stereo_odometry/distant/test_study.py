"""Selected estimator replays, selection weighting and corruption checks."""

from copy import deepcopy

import pytest

from rover_replay.records import digest
from ..centres import study as earlier
from ..exposure_transfer import capture
from . import angles, stream, study
from .test_observations import displacement
from .test_support import pair, texture


def grid():
    groups = {}
    for n, v, _ in earlier.cases("dev"):
        groups.setdefault(str(n), {})[v] = {k: 1.0 for k in ("stock", *angles.TRIALS)}
    return groups


def test_equal_weight_per_section_model_selection():
    values = grid()
    for case in values["22"].values():
        case["signed"] = 0.1
    values["8"]["original"]["joint"] = 0.9
    values["21"]["original"]["joint"] = 0.95
    pick = study.choose(values)
    assert pick["primary"] == "signed" and not pick["qualified"]
    assert pick["costs"]["signed"] == pytest.approx(0.7)
    values["8"]["original"]["signed"] = 0.9
    assert study.choose(values)["qualified"]
    del values["22"]["glare"]
    with pytest.raises(ValueError, match="incomplete"):
        study.choose(values)
    with pytest.raises(ValueError, match="unexpected"):
        study.factor({"12": 1.0, "8": 1.0, "21": 1.0})


def test_sealed_selection_verifies_forecasts_scales_and_sources(tmp_path):
    forecasts = capture.write(tmp_path / "dev-forecasts.json", {"fixture": 1})
    scores = grid()
    ratios = {"8": 0.995, "21": 0.997, "22": 1.0}
    choice = dict(
        format="distant-selection-1",
        forecasts=forecasts,
        code=study.sources(),
        scores=scores,
        selection=study.choose(scores),
        ratios=ratios,
        factor=study.factor(ratios),
    )
    path = tmp_path / "choice.json"
    key = capture.write(path, choice)
    assert study.frozen(tmp_path, key) == choice
    with pytest.raises(ValueError, match="different"):
        study.frozen(tmp_path, "incorrect")
    for modified in (
        dict(choice, code={}),
        dict(choice, factor=1.0),
        dict(choice, selection={}),
    ):
        path.write_bytes(study.canonical(modified))
        with pytest.raises(ValueError, match="different"):
            study.frozen(tmp_path, digest(path.read_bytes()))


def test_stream_agrees_with_sealed_angles_and_stops_on_failure():
    view = pair(texture(), 0)
    estimator = stream.Reader("joint")
    baseline = [dict(accepted=False, transform=None)]
    result = []
    events = []
    for i in range(12):
        step = displacement() if i not in (0, 6) else None
        if i:
            baseline.append(
                dict(
                    accepted=step is not None,
                    transform=step.tolist() if step is not None else None,
                )
            )
        actual, event = estimator.step(i * 100_000, view, step)
        if event:
            events.append((i, event))
        result.append(
            dict(
                accepted=actual is not None,
                transform=actual.tolist() if actual is not None else None,
            )
        )
    assert [i for i, _ in events] == [4, 10]
    assert result == angles.apply(deepcopy(baseline), events, 1.0)[0]
    with pytest.raises(ValueError, match="clock"):
        estimator.step(0, view, None)
    with pytest.raises(ValueError, match="aborted"):
        estimator.step(1_200_000, view, None)


def test_shape_is_invariant_to_a_single_rotation_with_gaps():
    rows = []
    for i in range(451):
        r = displacement(0.5)
        r[:3, :3] = study.attitude.exp([0.0, 0.002, 0.0])
        rows.append(
            dict(
                accepted=i not in (0, 78),
                transform=r.tolist() if i not in (0, 78) else None,
            )
        )
    xyz = study.measure.Chain.from_rows(rows).xyz
    gps = xyz @ study.attitude.exp([0.11, -0.45, 0.27])
    gps[78:] += gps[77]
    score, detail = study.shape(gps, dict(stock=rows))
    assert score["stock"] < 1e-10
    assert detail["stock"]["100"]["n"] > 50
    with pytest.raises(ValueError, match="coverage"):
        study.shape(gps, dict(stock=rows, joint=[*rows[:-1], rows[0]]))
