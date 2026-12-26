"""Small regression cases for uncertainty, paired evidence and replay geometry."""

from __future__ import annotations

from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from grip_search.archive import Small
from rover_replay.records import parse
from . import (
    archive,
    bundles,
    confirm,
    confirmation_trial,
    contrast,
    demo,
    sensors,
    summary,
)
from low_obstacles.geometry import Basis


def test_best_global_mixture():
    e = np.array([[1, -1, 4, 4, 4], [1, -1, 3, 3, 3]], np.float32)
    fixed = sensors.fixed(e)
    assert np.all(fixed.mixture >= 0)
    assert np.isclose(fixed.mixture.sum(), 1)
    assert np.allclose(e @ fixed.mixture, 0, atol=1e-6)


def test_bootstrap_keeps_failed_and_paired_episodes():
    row = summary.estimate([0, 1, 0, -1, 0, 1, 0, 0])
    assert row["positive"] == 2 and row["negative"] == 1 and row["mean"] == 12.5
    assert row == summary.estimate([0, 1, 0, -1, 0, 1, 0, 0])
    assert row["interval95"][0] < 0 < row["interval95"][1]


def test_evidence_cannot_fill_missing_side():
    frame = Basis(0.51, 0.08, 0.0)
    valid = contrast.Y > 0
    feat = contrast.Evidence(frame, np.zeros((*valid.shape, 2)), valid)
    with pytest.raises(ValueError, match="unobserved"):
        feat.corridor(frame)
    with pytest.raises(ValueError, match="invalid color"):
        replace(feat, scores=np.ones_like(feat.scores))


def test_tail_and_sensor_splits():
    sample = [dict(appearance=float(i), corroborated=float(i + 1)) for i in range(100)]
    values = confirm.cutoffs(sample)
    assert values == dict(appearance=90.0, corroborated=91.0)
    with pytest.raises(ValueError, match="insufficient"):
        confirm.cutoffs(sample[:90])
    primary = {
        archive.fixture(part, i).seed
        for part, n in archive.SIZES.items()
        for i in range(n)
    }
    fresh = {
        confirmation_trial.fixture(part, i).seed
        for part, n in confirmation_trial.SIZES.items()
        for i in range(n)
    }
    assert not fresh & primary and len(fresh) == sum(confirmation_trial.SIZES.values())


def test_verified_replay_exports_body_and_both_maps(tmp_path):
    b = bundles.load()
    item = Small(93656003, "low", "holes")
    entry = demo.export(
        tmp_path, "paired", "recovery", item, b.readers, b.model, b.limits
    )
    doc = parse((tmp_path / entry["file"]).read_bytes())
    assert doc["approval"] is False and doc["scope"] == "synthetic"
    assert not doc["decisions"]["baseline"]["trace"]
    assert doc["decisions"]["fused"]["verified"]
    path = doc["decisions"]["fused"]["trace"]
    assert path[-1]["phase"] == "verify" and len(path) > 200
    assert all(a["ms"] < b["ms"] for a, b in zip(path, path[1:]))
    assert set(path[0]["boxes"]) == set(demo.BOXES)
    assert doc["motion_challenge"]["stopped"] == dict(observed=False, fault=True)
    for view in doc["views"]:
        raw, adjusted = [
            cv.imread(str(tmp_path / view[k]), cv.IMREAD_UNCHANGED)
            for k in ("baseline_axial", "fused_axial")
        ]
        assert raw.dtype == np.uint16 and adjusted.shape == raw.shape
        assert not adjusted[raw == 0].any()


def test_color_veto_only_withdraws_existing_grip():
    from . import calibrate

    b = bundles.load()
    spec, rgb, z = calibrate.unpack(Small(93656003, "low", "holes"))
    t = dict.fromkeys(confirm.CHECKS, 500.0)
    many = confirm.inspect(spec, rgb, z, b, t)
    fast, scores = confirm.single(spec, rgb, z, b, t)
    assert scores is not None and scores == many.scores["guarded"]
    d = many.decisions["guarded"]
    assert d.proposed and d.frames == 9
    assert all(v == many.decisions[k] for k, v in fast.items())
    assert fast["corroborated"] == d
    strict = dict.fromkeys(confirm.CHECKS, 0.000001)
    stopped, _ = confirm.single(spec, rgb, z, b, strict)
    assert stopped["guarded"] == d and not stopped["corroborated"].proposed
    assert stopped["corroborated"].reason == "paired_veto"
    missing = confirm.verdict(d, None, "corroborated", t)
    assert missing.reason == "paired_support" and not missing.proposed
    with pytest.raises(ValueError, match="thresholds"):
        confirm.single(spec, rgb, z, b, dict(t, corroborated=float("nan")))


def test_saved_capture_stays_offline_and_requires_exact_arrays(tmp_path):
    from rover_replay.records import canonical
    from . import review

    case = Small(93656003, "low", "holes")
    spec, payload = case.images()
    (tmp_path / "capture.json").write_bytes(canonical(spec) + b"\n")
    images = tmp_path / "frames.npz"
    images.write_bytes(payload)
    b = bundles.load()
    doc = review.inspect(tmp_path, b)
    assert doc["approval"] is False and doc["scope"] == "offline-diagnostic"
    assert doc["decisions"]["guarded"]["proposed"]
    assert not doc["decisions"]["baseline"]["proposed"]
    assert set(doc["decisions"]["guarded"]["proposal"]) == {
        "view",
        "pixel",
        "surface_score",
    }
    images.write_bytes(payload[:-1])
    with pytest.raises(ValueError):
        review.inspect(tmp_path, b)


def test_contact_stops_between_controller_samples():
    """Document a failure of the less restrictive development ablation."""
    from . import calibrate, policy
    from grasp_revisit import trial

    item = Small(93658213, "low", "holes")
    b = bundles.load()
    spec, rgb, z = calibrate.unpack(item)
    result = policy.inspect(spec, rgb, z, b.readers, b.model, b.limits, only="learned")
    decision = result.decisions["learned"]
    scored = trial.score(item, {"learned": decision})["learned"]
    assert scored["unintended_contact"] and not scored["verified"]
    samples, hit = demo.replay(item, decision, scored["transfer"])
    assert samples[-1]["ms"] < hit["ms"] == 1722
    assert hit["part"] == "left_pad" and len(hit["position_m"]) == 3
    assert set(hit["boxes"]) == set(demo.BOXES)


def test_changed_confirmation_thresholds_rejected(tmp_path):
    from rover_replay.records import canonical

    examples = [dict(appearance=1.0, corroborated=2.0) for _ in range(12)]
    data = dict(
        **confirm.identity(),
        pilot=True,
        count=32,
        first=1281001000,
        inputs="0" * 64,
        scores=examples,
        thresholds=confirm.cutoffs(examples, pilot=True),
    )
    path = tmp_path / "observed.json"
    path.write_bytes(canonical(data) + b"\n")
    assert confirm.limits(path, pilot=True)[0] == data["thresholds"]
    with pytest.raises(ValueError, match="unmatched"):
        confirm.limits(path)
    data["thresholds"]["corroborated"] = 3.0
    path.write_bytes(canonical(data) + b"\n")
    with pytest.raises(ValueError, match="unmatched"):
        confirm.limits(path, pilot=True)
