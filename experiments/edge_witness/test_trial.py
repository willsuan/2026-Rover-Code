from copy import deepcopy
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
from rover_replay.records import canonical, digest, parse

from . import trial as A, support as P, reader as Y, score, demo

T = A.T


@pytest.fixture(scope="module")
def observed(tmp_path_factory):
    return synthetic_pair(tmp_path_factory)


def synthetic_pair(tmp_path_factory):
    cv.setNumThreads(1)
    folder = tmp_path_factory.mktemp("outer_pair")
    # A geometric control exercises all data paths without a ranker refit.
    model = folder / "pilot.json"
    pilot = dict(
        format="static-depth-registration-v1",
        scope="synthetic",
        approval=False,
        pilot=True,
        features=list(T.E.NAMES),
        models={
            k: dict(weights=T.R.geometry().tolist(), margin=0.04) for k in T.R.BASELINES
        },
    )
    model.write_bytes(canonical(pilot) + b"\n")
    inputs = A.Inputs.load(model, True)
    previous, _ = T.evaluate("matched", 14, inputs.static, True)
    T.vector(previous, "matched", True, inputs.static)
    original = canonical(previous)
    row, archive = A.evaluate("matched", previous, inputs, True)
    A.vector(row, previous, inputs.plans, True)
    assert canonical(previous) == original
    return folder, previous, row, archive, inputs


def test_calibrated_measurements_and_matching_central_history(observed):
    _, previous, row, archive, inputs = observed
    assert set(row["observations"]) == set(A.CASES)
    assert set(row["checks"]) == set(A.X.STREAMS)
    for records in row["checks"].values():
        assert len(records) == 2 * P.BURST
        assert max(q["max_m"] for q in records) < 1e-8
    assert row["original"] == digest(canonical(previous))
    assert row["streams"]["skirt_common"] != row["streams"]["fixed"]
    plan = inputs.plans[P.PRIMARY]
    z = A.sample(archive, plan, A.CASES["common"])
    blank = A.sample(archive, plan, A.CASES["blind_common"])
    first = A.sample(archive, plan, A.CASES["first_common"])
    assert np.isnan(blank).all()
    mask = P.eye(plan.pixels) == 0
    assert np.array_equal(z[:, mask], first[:, mask], equal_nan=True)
    assert np.isnan(first[:, ~mask]).all()
    assert np.isfinite(z).any()


def test_invalid_prior_and_reordered_samples_are_rejected(observed):
    _, previous, _, _, inputs = observed
    issued = Path(T.__file__).with_name("model.json")
    with pytest.raises(ValueError, match="unknown static model"):
        A.Inputs.load(issued, True)
    for changed in ("transfer", "timestamps", "force_n"):
        bad = deepcopy(previous)
        bad["measurements"][T.S.RAW][changed] = None
        with pytest.raises(ValueError, match="physical transfer"):
            A.reconstruct("matched", bad, inputs, True)
    with pytest.raises(ValueError, match="prior"):
        Y.active(None, "ambiguous")
    with pytest.raises(ValueError, match="prior"):
        Y.active(P.Change((3.0, 0.0)), "small_correction")


def test_observer_rejects_changes_in_a_sealed_decision(observed):
    _, previous, row, _, inputs = observed
    mutated = deepcopy(row)
    data = mutated["observations"]["common"][str(P.PRIMARY)]
    data["withdraw"]["grouped"] = not data["withdraw"]["grouped"]
    mutated["seal"] = digest(canonical([mutated["observations"], row["streams"]]))
    with pytest.raises(ValueError, match="peripheral decision"):
        A.vector(mutated, previous, inputs.plans, True)


@pytest.mark.parametrize(
    "fault",
    ["order", "truncate", "delay", "duplicate", "width", "labels", "survey", "depth"],
)
def test_blinded_record_decoder_rejects_changes(observed, tmp_path, fault):
    _, previous, row, archive, inputs = observed
    path = tmp_path / "common"
    record = demo.export(
        tmp_path, "common", previous, row, archive, inputs.plans, P.PRIMARY, False
    )
    expected = Y.review(path, inputs.plans)
    assert record["measured"] == expected
    meta = path / "packet.json"
    packet = parse(meta.read_bytes())
    depth = path / "depth.f32"
    ids = path / "pixels.i32"
    if fault == "order":
        values = np.frombuffer(ids.read_bytes(), "<i4")
        ids.write_bytes(values[::-1].tobytes())
    if fault == "truncate":
        depth.write_bytes(depth.read_bytes()[:-4])
    if fault == "depth":
        depth.write_bytes(np.ones(depth.stat().st_size // 4, "<f4").tobytes())
    if fault == "delay":
        packet["outer_ms"][1][-1] += 40
    if fault == "duplicate":
        for times in [packet["central_ms"], *packet["outer_ms"]]:
            times[1] = times[0]
    if fault == "width":
        packet["width"] = 160
    if fault == "labels":
        packet["truth"] = previous["measurements"][T.S.RAW]["truth"]
    if fault == "survey":
        packet["survey_sha256"] = "0" * 64
    meta.write_bytes(canonical(packet) + b"\n")
    with pytest.raises(ValueError):
        Y.review(path, inputs.plans)


def test_controls_and_all_refusals_stay_in_denominator(observed):
    _, previous, row, _, inputs = observed
    held, _ = T.evaluate("negative", 0, inputs.static, True)
    empty, stream = A.evaluate("negative", held, inputs, True)
    assert stream is None and not empty["observations"]
    flags = A.vector(empty, held, inputs.plans, True)
    assert not flags["withdraw"].any()
    truth = np.array([True, False])
    metric = score.account([previous, held], [row, empty], "common", truth)
    assert metric["starts"] == 2
    widths = metric["widths"]
    native = widths["160"]
    assert native["methods"]["grouped"] == metric["baseline"]["history"]
    assert native["methods"]["hybrid"] == metric["baseline"]["learned"]
    assert native["statistics"]["no_top"] == 1
    assert native["methods"]["strict"]["added_holds"] == 1
    outer = widths[str(P.PRIMARY)]
    assert outer["statistics"]["activated"] == 1
    assert outer["statistics"]["no_top"] == 0


@pytest.mark.parametrize("truth", [True, False])
def test_withdrawing_a_confirmation_cannot_recover_a_miss(truth):
    base = {
        k: np.array([v])
        for k, v in dict(
            accepted=True,
            confirmed=True,
            true=truth,
            false=not truth,
            inaccurate=True,
            missed=False,
            covered=False,
            excluded=True,
        ).items()
    }
    corrected = score.withdraw(np.array([True]), base)
    result = score.counts(corrected, base)
    assert result["added_holds"] == 1
    assert result["false_holds"] == 0
    assert result["lost_true"] == int(truth)
    assert result["removed_false"] == int(not truth)
    assert result["missed"] == int(truth)
    assert result["inaccurate"] == result["excluded"] == 0
