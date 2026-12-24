"""A five-Hz input schedule on a validated recording with independent poses."""

from __future__ import annotations

import pytest

from keyframe_motion import design, model, profile, quality
from rover_replay.records import canonical, digest, parse

import keyframe_review as reader
import make_visual_fixture as fixture


def encoded(x):
    return canonical(x) + b"\n"


@pytest.fixture(scope="module")
def sample():
    return fixture.specimen(357, "gap", "six", blocks=50)


@pytest.fixture
def detector(monkeypatch):
    # Deliberately use a fixed rule here so tests of the recording contract
    # and release bytes are independent of the model selection outcome.
    f = len(quality.FIELDS)
    diag = quality.Diagnostic((0.0,) * f, (1.0,) * f, (0.0,) * f, -3.0, 0.075, 1.0)
    release = profile.Release(
        model.Model(design.Recipe("fixed", "sparse"), {}),
        diag,
        "fixed_sparse",
        "a" * 64,
        "b" * 64,
    )
    raw = profile.encode(release)
    monkeypatch.setattr(profile, "PROFILE", digest(raw))
    monkeypatch.setattr(profile, "load", lambda: profile.decode(raw))
    return raw


def test_recording_schedule_without_reference(tmp_path, sample, detector):
    src = dict(sample)
    truth = src.pop("reference.json")
    fixture.write(tmp_path, src)
    actual = reader.review(tmp_path)
    assert actual["observed_wheels"] == "six" and actual["estimator_wheels"] == "none"
    assert actual["lost_scheduled"] == [10, 12, 14, 16]
    assert actual["lost"] == list(range(10, 18))
    assert actual["unsupported"] == actual["lost_scheduled"]
    assert actual["endpoint"]["radius_m"]["fixed"] == 0.075
    for block in actual["blocks"]:
        k = block["index"]
        if k % 2:
            assert not block["scheduled"] and not block["delivered"]
            assert block["reason"] == "between" and not block["matches"]
        else:
            assert block["scheduled"]
            for m in block["matches"]:
                assert m["anchor"] % 2 == 0 and m["anchor"] < k
                if m["kind"] == "long":
                    assert k % 10 == 0
        assert sum(m["weight"] for m in block["matches"]) + block[
            "prior_weight"
        ] == pytest.approx(1.0)
    recovery = actual["blocks"][17]
    assert recovery["matches"][0]["anchor"] == 8
    assert recovery["frame"]["ready_ns"] > recovery["frame"]["left_ns"]
    target = tmp_path / "reference.json"
    with pytest.raises(ValueError, match="changed keyframe"):
        reader.score(tmp_path, encoded(actual) + b" ", target)
    target.write_bytes(truth)
    summary = reader.score(tmp_path, encoded(actual), target)
    assert set(summary["methods"]) == {"prior", "keyframes"}
    ref = parse(truth)
    ref["readings"][4]["taken_ms"] += 1
    target.write_bytes(encoded(ref))
    with pytest.raises(ValueError, match="reference clock"):
        reader.score(tmp_path, encoded(actual), target)


def test_missing_initial_and_unused_odd_slots(tmp_path, sample, detector):
    body = parse(sample["body.json"])
    spec = parse(sample["frames/run.json"])
    even = [i for i in range(len(body["pairs"])) if not i % 2]
    excluded = {body["pairs"][i]["sample"] for i in even if body["pairs"][i]}
    spec["observations"] = [
        r for r in spec["observations"] if r["sample"] not in excluded
    ]
    body["camera_sha256"] = digest(encoded(spec))
    for i in even:
        body["pairs"][i] = None
    fixture.write(
        tmp_path,
        dict(sample, **{"body.json": encoded(body), "frames/run.json": encoded(spec)}),
    )
    report = reader.review(tmp_path)
    assert report["initial"] is None
    assert report["unsupported"] == even[1:]
    assert report["missing"] == 25
    assert all(report["endpoint"]["flags"].values())
    for item in report["blocks"]:
        assert item["observer"]["prior"] == item["observer"]["keyframes"]


def test_suppress_radius_outside_calibration_contract(detector):
    x = profile.load()
    assert reader.diagnose("bench", [None] * 50, [], x) is None
    assert reader.diagnose("synthetic", [None] * 49, [], x) is None
    with pytest.raises(ValueError, match="release"):
        profile.decode(detector + b" ")
    values = parse(detector)
    values["fields"].reverse()
    raw = encoded(values)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(profile, "PROFILE", digest(raw))
        with pytest.raises(ValueError, match="incompatible"):
            profile.decode(raw)


def test_frozen_release_and_complete_comparison(tmp_path, sample):
    release = profile.load()
    assert release.name == release.reader.recipe.kind == "dense_bias"
    assert sum(v.size for v in release.reader.weights.values()) == 20355
    assert (
        release.reader.key
        == "99c1b6fe9780bff47e95aaf162adf1969bd72452a30b57259ac5615b261f86bc"
    )
    assert profile.encode(release) == profile.PATH.read_bytes()
    fixture.write(tmp_path, sample)
    report = reader.review(tmp_path, with_dual=True)
    assert report["reader"] == profile.PROFILE
    assert report["endpoint"]["radius_m"]["fixed"] == pytest.approx(0.11225320744)
    assert report["endpoint"]["flags"]["scheduled_image_loss"]
    assert not report["endpoint"]["flags"]["unsupported_one_second"]
    assert report["endpoint"]["longest_unsupported_ms"] == 800
    assert report["lost_scheduled"] == [10, 12, 14, 16]
    assert report["blocks"][17]["matches"][0]["anchor"] == 8
    assert report["blocks"][19]["matches"][0]["anchor"] == 18
    values = reader.score(
        tmp_path, encoded(report), tmp_path / "reference.json", with_dual=True
    )
    assert set(values["methods"]) == {"prior", "targeted", "keyframes"}
    with pytest.raises(ValueError, match="changed keyframe"):
        reader.score(tmp_path, encoded(report), tmp_path / "reference.json")


def test_unmatched_rig_and_recorded_control(tmp_path, sample):
    files = dict(sample)
    body = parse(files["body.json"])
    spec = parse(files["frames/run.json"])
    rates = parse(files["rates.json"])
    for doc in (body, spec, rates):
        doc["origin"] = "recorded"
    files["frames/run.json"] = encoded(spec)
    files["rates.json"] = encoded(rates)
    body["rates_sha256"] = digest(files["rates.json"])
    body["camera_sha256"] = digest(files["frames/run.json"])
    files["body.json"] = encoded(body)
    files.pop("reference.json")
    fixture.write(tmp_path, files)
    result = reader.review(tmp_path)
    assert result["origin"] == "recorded" and result["endpoint"] is None
    body["body_from_optical"][2][3] += 0.005
    (tmp_path / "body.json").write_bytes(encoded(body))
    with pytest.raises(ValueError, match="nominal rig"):
        reader.review(tmp_path)
