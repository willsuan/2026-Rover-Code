"""Synthetic end-to-end checks for selection, scope and secondary distance decisions."""

from copy import deepcopy
import numpy as np
import pytest

from rover_replay.records import digest
from ..exposure_transfer import capture, faults
from . import bench, fit, geometry, model, study
from .test_geometry import rows, reference


def camera(n=145):
    data = rows(n)
    for i, row in enumerate(data):
        row.update(reason="ok" if i else "initial", frame=100 + i, stamp_us=i * 100_000)
    return data


def test_evaluation_requires_exact_fit_and_preserves_the_original_reader(tmp_path):
    data = camera()
    route = geometry.Route.observed(data, reference(data))
    result = fit.compare({n: route for n in fit.TRAINING})
    folder = tmp_path / "fit"
    key = capture.write(
        folder / "fit.json",
        dict(
            format="stereo-path-fit-1",
            inputs={str(n): "control" for n in fit.TRAINING},
            code=study.sources(),
            **result,
        ),
    )
    lock, models = study.frozen(folder, key)
    assert lock["selection"]["primary"] in model.ANGULAR
    assert set(models) == set(model.WIDTH)
    with pytest.raises(ValueError, match="unknown fit"):
        study.frozen(folder, digest(b"wrong"))
    predictions, hashes = study.predict(data, models)
    assert predictions["factory"] == data
    assert len(hashes) == len(model.WIDTH)
    durations = bench.block(models, 2, predictions)
    assert all(len(run["joint"]) == len(data) for run in durations)


def test_scalar_decision_checks_every_view_and_opens_no_survey_for_missing_data(
    tmp_path,
):
    data = camera(210)
    models = dict(
        factory=model.Correction("factory", 1.0),
        scalar=model.Correction("scalar", 0.994),
    )
    outputs, _ = study.predict(data, models)
    gps = reference(outputs["scalar"])
    trial = study.assess(np.eye(3), gps, outputs)
    values = {
        v: deepcopy(trial["comparisons"]["scalar"]["factory"]) for v in faults.VIEWS
    }
    assert study.distance_gate(values)["passed"]
    values["veil"]["steps"]["test"]["new_over_1m"] = 1
    values["asymmetric"]["windows"]["10"]["test"]["success"] = 0
    result = study.distance_gate(values)
    assert not result["passed"]
    assert not result["checks"]["success"] and not result["checks"]["steps"]
    del values["glare"]
    with pytest.raises(ValueError, match="all views"):
        study.distance_gate(values)
    with pytest.raises(ValueError, match="missing forecast"):
        study.score(tmp_path, tmp_path, "eval", {}, {}, "missing")


def test_predictions_do_not_receive_index_or_stamp():
    original = camera()
    shifted = deepcopy(original)
    for i, row in enumerate(shifted):
        row["stamp_us"] += 10_000_000_000 + i
        row["frame"] += 2000
    correction = model.Correction("joint", 0.995, (0.7,) * model.width("joint"))
    first = model.apply(correction, original)
    second = model.apply(correction, shifted)
    assert [r["transform"] for r in first] == [r["transform"] for r in second]
