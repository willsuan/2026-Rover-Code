from copy import deepcopy
import cv2 as cv
import pytest
from rover_replay.records import canonical, digest, parse
from . import single, demo, evidence as E, rank as R, reader as Y, score, trial as T


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    cv.setNumThreads(1)
    folder = tmp_path_factory.mktemp("static_pair")
    model = folder / "model.json"
    # The fixture tests transport of the optical observations and votes. No
    # training set is needed. Both reviewers use the fixed geometry score.
    record = dict(
        format="static-depth-registration-v1",
        scope="synthetic",
        approval=False,
        pilot=True,
        features=list(E.NAMES),
        models={
            k: dict(weights=R.geometry().tolist(), margin=0.04) for k in R.BASELINES
        },
    )
    model.write_bytes(canonical(record) + b"\n")
    inputs = T.Inputs.load(model, True)
    for i in range(T.G.PILOT_SIZES["matched"]):
        row, payload = T.evaluate("matched", i, inputs, True, collect=True)
        if payload and T.change(row["observed"]["common"], "history") is not None:
            break
    else:
        pytest.fail("no admitted shared-error observation")
    T.vector(row, "matched", True, inputs)
    return folder, model, inputs, row, payload


def test_unapproved_model_cannot_run_a_held_condition(observed):
    with pytest.raises(ValueError, match="unknown static model"):
        Y.load_model(observed[1], False)


def test_motion_and_camera_history_do_not_depend_on_the_extra_veto(observed):
    row = observed[3]
    source = row["sources"]
    assert len({source[k]["transforms"] for k in T.EXPOSURES}) == 1
    assert (
        source["nominal"]["depth"]
        == source["coupled"]["depth"]
        != source["moved"]["depth"]
    )
    evidence = row["observed"]
    for k in ("nominal", "moved", "common"):
        assert evidence[k]["reference"] == evidence["missing_" + k]["reference"]
    assert (
        evidence["coupled"]["reference"]["original"]
        == evidence["common"]["reference"]["original"]
    )
    assert evidence["coupled"]["methods"]["history"]["state"] == "withheld"
    assert (
        evidence["missing_common"]["methods"]["strict_learned"]["state"] == "withheld"
    )
    assert evidence["missing_common"]["gates"]["learned"]["reason"] == "missing_history"
    assert (
        evidence["common"]["methods"]["history"]
        == evidence["missing_common"]["methods"]["learned"]
    )


@pytest.mark.parametrize("key", ("condition", "sensor", "result", "label", "receipt"))
def test_changed_control_fails_ledger_check(observed, key):
    _, _, inputs, original, _ = observed
    row = deepcopy(original)
    if key == "condition":
        del row["observed"]["moving_common"]
    if key == "sensor":
        row["observed"]["common"]["reference"]["feedback"]["request"]["yaw_rad"] += 0.03
    if key == "result":
        row["observed"]["common"]["methods"]["learned"] = dict(reason="changed")
    if key == "label":
        row["obstacles"] += 1
    if key == "receipt":
        row["sources"]["moved"]["depth"] = row["sources"]["nominal"]["depth"]
    row["seal"] = digest(canonical([row["observed"], row["sources"]]))
    with pytest.raises(ValueError):
        T.vector(row, "matched", True, inputs)


def test_eligibility_and_missing_feedback_are_in_denominator(observed):
    _, _, inputs, release, _ = observed
    negative, _ = T.evaluate("negative", 0, inputs, True)
    T.vector(negative, "negative", True, inputs)
    scorecard = score.account([negative, release], "missing_common", effects=True)
    assert scorecard["starts"] == 2 and scorecard["captures"] == 1
    assert scorecard["methods"]["strict_geometry"]["withheld"] == 2
    assert scorecard["methods"]["history"]["inaccurate"] == 1
    assert scorecard["methods"]["strict_geometry"]["false_holds"] == 0


@pytest.mark.parametrize(
    "condition",
    ("moving_common", "moved", "missing_moved", "missing_common", "nominal"),
)
def test_replay_checks_recording_and_pair_bindings(observed, tmp_path, condition):
    _, model, _, row, payload = observed
    before = tmp_path / "before"
    prior = demo.prior(before, payload[0], row, False)
    receipt = demo.export(
        tmp_path, "unit", row, condition, payload, model, before, prior, True, False
    )
    capture = tmp_path / receipt["capture_folder"]
    if condition.startswith("missing_"):
        before = None
    marker = row["plan"]["marker_mm"]
    review = Y.review(before, capture, marker, model, True)
    assert review["approval"] is False
    assert canonical(review["result"]) == canonical(row["observed"][condition])
    for name in single.POLICIES:
        fast = single.review(before, capture, marker, model, name, True)
        assert fast["approval"] is False
        single.verify(fast["result"], review["result"], name)
        if condition == "missing_common" and name.startswith("strict"):
            assert fast["result"]["solves"] == 0
            assert fast["result"]["gate"]["reason"] == "missing_history"
    item = capture / "static.json"
    binding = parse(item.read_bytes())
    binding["tracking_sha256"] = "0" * 64
    item.write_bytes(canonical(binding) + b"\n")
    with pytest.raises(ValueError, match="unbound"):
        Y.review(before, capture, marker, model, True)


def test_prior_hold_does_not_compute_unnecessary_depth_maps():
    held = dict(reason="plate_hold", state="withheld", frame=None, radius_mm=None)
    reference = dict(methods=dict(history=held, independent=held))
    result = Y.compare(None, None, reference, None)
    assert result["evidence"] is None
    assert all(v == held for v in result["methods"].values())


def test_unavailable_optical_disk_is_not_counted_as_covered(observed):
    _, _, _, row, _ = observed
    accepted = row["observed"]["common"]["methods"]["history"]
    assert score.disk(row, "common", dict(accepted, radius_mm=None)) is None
    assert score.disk(row, "common", dict(accepted, reason="held")) is None
    subset = score.account([row], "common", effects=False)
    for data in subset["methods"].values():
        assert (
            data["accepted"]
            == data["covered"] + data["excluded"] + data["unscored_accepted"]
        )


def test_overlay_keeps_physical_angles_separate_from_logged_errors():
    genuine = demo.intervention("moving_moved")
    assert genuine["lens_yaw_rad"] == genuine["obstacle_yaw_rad"] == T.F.LARGE
    assert genuine["print_yaw_rad"] == genuine["log_offset_rad"] == 0
    shared = demo.intervention("moving_common")
    assert shared["print_yaw_rad"] == shared["obstacle_yaw_rad"] == -T.F.LARGE
    assert (
        shared["lens_yaw_rad"] == 0
        and shared["encoder_offset_rad"] == shared["log_offset_rad"]
    )
    assert demo.intervention("small_common")["print_yaw_rad"] == -T.F.SMALL
    assert demo.intervention("coupled")["log_offset_rad"] == 0
