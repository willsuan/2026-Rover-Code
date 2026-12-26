"""The trajectory reader consumes an audited prefix and no scoring labels."""

from __future__ import annotations
from importlib.util import find_spec

import numpy as np
import pytest

import make_visual_fixture as fixture
import precision_review as precision
from precision_motion import profile
from rover_replay.records import canonical, digest, parse


def body(x):
    return canonical(x) + b"\n"


@pytest.fixture(scope="module")
def gap():
    return fixture.specimen(357, "gap", "six")


def repack(sample, record, frames, rates):
    files = {**sample, "frames/run.json": body(frames), "rates.json": body(rates)}
    record["camera_sha256"] = digest(files["frames/run.json"])
    record["rates_sha256"] = digest(files["rates.json"])
    files["body.json"] = body(record)
    return files


def documents(data):
    return tuple(parse(data[k]) for k in ("body.json", "frames/run.json", "rates.json"))


def test_gaps_age_and_reacquisition_scored_separately(tmp_path, gap):
    files = dict(gap)
    reference = files.pop("reference.json")
    fixture.write(tmp_path, files)
    x = precision.review(tmp_path, with_dual=True)
    assert x["scope"] == "passive-diagnostic" and x["approval"] is False
    assert x["observed_wheels"] == "six" and x["estimator_wheels"] == "none"
    assert x["unsupported"] == x["lost_scheduled"] == [10, 12, 14, 16]
    assert x["lost"] == list(range(10, 18))
    assert x["blocks"][16]["pair_age_ms"] == 900
    assert x["blocks"][17]["matches"][0]["anchor"] == 8
    assert x["blocks"][17]["match_age_ms"] == 0
    for slot in x["blocks"]:
        i = slot["index"]
        if i % 2:
            assert slot["reason"] == "between"
            assert (
                not slot["scheduled"] and not slot["delivered"] and not slot["matches"]
            )
        for match in slot["matches"]:
            assert match["anchor"] % 2 == 0 and 0 <= match["anchor"] < i
            assert match["separation_ms"] == 100 * (i - match["anchor"])
            if match["kind"] == "long":
                assert i % 2 == 0 and match["separation_ms"] == 1000
        total = slot["prior_weight"] + sum(
            m["direct_weight"] + m["broad_weight"] for m in slot["matches"]
        )
        assert total == pytest.approx(1.0)
    path = tmp_path / "reference.json"
    path.write_bytes(reference)
    score = precision.score(tmp_path, body(x), path, with_dual=True)
    assert score["approval"] is False
    assert set(score["methods"]) == {"targeted", "precision", "prior"}
    assert set(score["radius_check"]) == {"fixed", "elapsed", "recurrent"}
    assert all(info["mean_m"] > 0 for info in score["radius_check"].values())
    with pytest.raises(ValueError, match="changed precision"):
        precision.score(tmp_path, body(x), path)
    changed = parse(reference)
    changed["readings"][-1]["taken_ms"] += 1
    path.write_bytes(body(changed))
    with pytest.raises(ValueError, match="reference clock"):
        precision.score(tmp_path, body(x), path, with_dual=True)


def test_native_replay_agrees_to_submicrometre(tmp_path, gap):
    fixture.write(tmp_path, gap)
    regular = precision.review(tmp_path)
    assert regular["backend"] == "reference"
    if find_spec("_ground_alignment") is None:
        with pytest.raises(ImportError):
            precision.review(tmp_path, native=True)
        return
    quick = precision.review(tmp_path, native=True)
    for one, two in zip(regular["blocks"], quick["blocks"], strict=True):
        assert one["reason"] == two["reason"]
        for name in ("x", "y", "yaw"):
            assert one["observer"]["precision"]["pose"][name] == pytest.approx(
                two["observer"]["precision"]["pose"][name], abs=1.0e-7, rel=0
            )


def test_no_measured_coverage_claim_and_nominal_mount_required(tmp_path, gap):
    record, frames, rates = documents(gap)
    for doc in (record, frames, rates):
        doc["origin"] = "recorded"
    files = repack(gap, record, frames, rates)
    del files["reference.json"]
    fixture.write(tmp_path, files)
    x = precision.review(tmp_path)
    assert x["origin"] == "recorded" and x["diagnostic"] is None
    assert all(z["simulated_radius_m"] is None for z in x["blocks"])
    record["body_from_optical"][2][3] += 0.005
    (tmp_path / "body.json").write_bytes(body(record))
    with pytest.raises(ValueError, match="nominal rig"):
        precision.review(tmp_path)


def test_missing_even_slots_cannot_use_intervening_images(tmp_path, gap):
    record, frames, rates = documents(gap)
    removed = {row["sample"] for row in record["pairs"][::2] if row}
    frames["observations"] = [
        f for f in frames["observations"] if f["sample"] not in removed
    ]
    record["pairs"][::2] = [None] * 26
    fixture.write(tmp_path, repack(gap, record, frames, rates))
    x = precision.review(tmp_path)
    assert x["initial"] is None and x["missing"] == 25
    for slot in x["blocks"]:
        assert slot["pair_age_ms"] is None and slot["match_age_ms"] is None
        assert slot["observer"]["prior"] == slot["observer"]["precision"]


def test_no_six_wheel_dependency_or_radius_on_short_drive(tmp_path, gap):
    short = fixture.specimen(357, "gap", "none", blocks=7)
    fixture.write(tmp_path / "short", short)
    fixture.write(tmp_path / "long", gap)
    x = precision.review(tmp_path / "short")
    y = precision.review(tmp_path / "long")
    assert x["intervals"] == 7 and x["diagnostic"] is None
    assert x["observed_wheels"] == x["estimator_wheels"] == "none"
    for a, b in zip(x["blocks"], y["blocks"][:7], strict=True):
        assert a["simulated_radius_m"] is None
        assert a["observer"] == b["observer"]
    score = precision.score(
        tmp_path / "short", body(x), tmp_path / "short/reference.json"
    )
    assert score["radius_check"] is None


def test_reject_even_unused_bad_clock_and_changed_parameters(tmp_path, gap):
    record, frames, rates = documents(gap)
    frames["observations"][1]["ready_ns"] += 120_000_000
    fixture.write(tmp_path, repack(gap, record, frames, rates))
    with pytest.raises(ValueError):
        precision.review(tmp_path)
    parts = {
        name: (profile.ROOT / f"{name}.json").read_bytes()
        for name in ("pose", "calibration", "scale")
    }
    assert np.isfinite(profile.decode(**parts).fixed)
    for key in parts:
        with pytest.raises(ValueError):
            profile.decode(**{**parts, key: parts[key] + b" "})
