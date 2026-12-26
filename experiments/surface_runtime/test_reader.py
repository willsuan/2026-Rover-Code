from copy import deepcopy

import cv2 as cv
import pytest
from rover_replay.records import canonical, digest
from static_witness import demo, trial as T, single as S

from . import depth as D, reader as R, audit, timing


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    cv.setNumThreads(1)
    root = tmp_path_factory.mktemp("prepared_history")
    model = root / "fixture.json"
    settings = dict(
        format="static-depth-registration-v1",
        scope="synthetic",
        approval=False,
        pilot=True,
        features=list(T.E.NAMES),
        models={
            k: dict(weights=T.R.geometry().tolist(), margin=0.04) for k in T.R.BASELINES
        },
    )
    model.write_bytes(canonical(settings) + b"\n")
    inputs = T.Inputs.load(model, True)
    row, payload = T.evaluate("matched", 14, inputs, True, collect=True)
    T.vector(row, "matched", True, inputs)
    prior = root / "pilot-before"
    identity = demo.prior(prior, payload[0], row, False)
    for key in ("common", "moved"):
        demo.export(
            root, "pilot", row, key, payload, model, prior, identity, True, False
        )
    return root, prior, model, row, inputs


@pytest.mark.parametrize("key", ["common", "moved"])
@pytest.mark.parametrize("policy", S.POLICIES)
def test_standalone_packet_is_byte_identical(observed, key, policy):
    root, before, model, row, _ = observed
    path = root / ("pilot-" + key)
    goal = row["plan"]["marker_mm"]
    classic = S.review(before, path, goal, model, policy, True)
    for cold in (False, True):
        optimized = R.review(before, path, goal, model, policy, True, cold=cold)
        assert canonical(optimized) == canonical(classic)


def test_missing_history_and_early_feedback_refusal(observed):
    root, before, _, row, inputs = observed
    path = root / "pilot-common"
    _, identity, old, window, feedback = R.load(before, path, row["plan"]["marker_mm"])
    bank = S.rotation.Bank.build(cache=False)
    source = D.Source.prepare(old, identity)
    missing = R.assess(None, None, window, feedback, inputs.models, bank)
    S.verify(missing, row["observed"]["missing_common"])
    with pytest.raises(ValueError, match="unmatched"):
        R.assess(source, digest(b"stale"), window, feedback, inputs.models, bank)
    unavailable = dict(feedback, request=None)
    answer = R.assess(source, identity, window, unavailable, inputs.models, bank)
    assert answer == S.assess(old, window, unavailable, inputs.models, bank)
    assert answer["solves"] == 0 and answer["evidence"] is None
    assert answer["decision"]["state"] == "withheld"


def test_missing_exposure_unavailable_during_decoding(observed):
    root, _, model, row, _ = observed
    with pytest.raises(ValueError, match="unbound"):
        R.review(
            None,
            root / "pilot-common",
            row["plan"]["marker_mm"],
            model,
            "learned",
            True,
        )


def test_timing_calls_preserve_measurement_and_gate(observed):
    root, before, _, row, _ = observed
    path = root / "pilot-common"
    _, receipt, previous, window, _ = R.load(before, path, row["plan"]["marker_mm"])
    prepared = D.Source.prepare(previous, receipt)
    record = audit.clocks(
        previous,
        prepared,
        receipt,
        T.E.clouds(*previous, 9),
        T.E.clouds(*window.inputs[:2], 5),
        row["observed"]["common"],
        window,
        2,
    )
    assert record["usable"]
    times = dict(preparation=[1.0, 1.0], cases=dict(common=record))
    decision = dict(observed=dict(common=row["observed"]["common"]))
    timing.validate(times, decision)
    summary = timing.report([times], digest(b"check"))
    assert summary["available"]["count"] == 1
    assert summary["usable"]["count"] == 1 and summary["missing"] is None
    changed = deepcopy(times)
    changed["cases"]["common"]["times"]["cold"][1] = -1
    with pytest.raises(ValueError, match="timing"):
        timing.validate(changed, decision)


def test_missing_capture_is_present_in_the_ledger(observed):
    inputs = observed[-1]
    row, _ = T.evaluate("negative", 0, inputs, True)
    outcome, clock = audit.evaluate("negative", row, inputs, True)
    assert not audit.vector(outcome, row).any()
    timing.validate(clock, row)
    result = dict(outcome, single={"common": digest(b"bad")})
    with pytest.raises(ValueError, match="audit"):
        audit.vector(result, row)
