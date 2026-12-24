"""Coverage for a passive forecast joined to historical stereo and pose logs."""

from pathlib import Path
import subprocess
import sys
from copy import deepcopy
import math
import numpy as np
import pytest

from rover_replay.records import canonical, parse, digest
import forecast_review as F
import make_visual_fixture as fixture


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("camera-forecast")
    records = fixture.specimen(357, "clean", "none", blocks=24)
    fixture.write(root, records)
    visual = F.V.review(root)
    return root, visual, records


def test_exact_reader_and_no_heavy_frameworks():
    script = (
        "from visual_response import profile; import sys; "
        "assert profile.load().kind=='recurrent'; "
        "assert 'torch' not in sys.modules and 'mujoco' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", script], check=True)
    raw = F.profile.PATH.read_bytes()
    with pytest.raises(ValueError):
        F.profile.decode(raw + b"\n")


def test_later_observations_do_not_change_forecast(sample):
    _, v, records = sample

    def run(d):
        return F.generate(d, records["rates.json"])["windows"]

    actual = run(v)
    changed = deepcopy(v)
    changed["blocks"][20]["observer"][v["method"]]["velocity"] = (0.1, 0.5)
    comparison = run(changed)
    assert actual[0] == comparison[0]
    assert (
        actual[1]["as_issued"]["recurrent"] != comparison[1]["as_issued"]["recurrent"]
    )
    assert actual[1]["as_issued"]["blind"] == comparison[1]["as_issued"]["blind"]
    assert [r["horizon"] for r in actual] == [4, 3, 2, 1]


def test_future_request_can_only_change_its_suffix(sample):
    _, v, records = sample
    u = F.issued(records["rates.json"], v)

    def estimate(plan):
        return F.infer(F.profile.load(), u[:20], v["blocks"][:20], plan)

    orig = estimate(u[20:])
    changed = u[20:].copy()
    changed[2:] = -0.4
    y = estimate(changed)
    assert orig["hypothetical_zero"] == y["hypothetical_zero"]
    for k in F.METHODS:
        a, b = orig["as_issued"][k], y["as_issued"][k]
        np.testing.assert_allclose(a[:2], b[:2], atol=1e-7)
        assert a != b


@pytest.mark.parametrize(
    "issue", ["rate", "short", "camera", "layout", "id", "steps", "profile"]
)
def test_refuse_unknown_contract(sample, issue):
    _, v, records = sample
    original = records["rates.json"]
    doc = parse(original)
    changed = deepcopy(v)
    if issue == "rate":
        doc["readings"][-1]["request"][0] += 0.001
    if issue == "camera":
        changed["camera_profile"] = None
    if issue == "profile":
        changed["method"] = "guard"
    if issue == "layout":
        changed["layout"] = "six"
    if issue == "short":
        doc["readings"] = doc["readings"][:-20]
        doc["blocks"] = 20
        changed["blocks"] = v["blocks"][:20]
    if issue == "id":
        changed["key"] = "other"
    if issue == "steps":
        changed["blocks"] = v["blocks"][:-1]
    raw = canonical(doc) + b"\n"
    changed["rates_sha256"] = digest(raw)
    with pytest.raises(ValueError):
        F.issued(raw, changed)


def test_reference_timestamp_and_orientation():
    # A left-facing robot travels forward across the heading wrap.
    poses = np.array([[1.0, 2.0, math.pi / 2], [1.0, 3.0, -3 * math.pi / 2 + 0.02]])
    a = F.relative(poses, 0, 1)
    np.testing.assert_allclose(a[:2], [1.0, 0.0], atol=1e-14)
    w = dict(
        completed=1, horizon=1, as_issued={k: [[1.0, 0.0, 0.0]] for k in F.METHODS}
    )
    out = F.errors(poses, [w], 1)
    assert out["methods"]["recurrent"]["mean_rad"] == pytest.approx(0.02)
    assert out["methods"]["blind"]["mean_m"] < 1e-12
    assert F.errors(poses, [w], 10) is None


def test_reference_opened_only_for_unchanged_forecast(sample, tmp_path):
    root, v, records = sample
    results = F.generate(v, records["rates.json"])
    p = tmp_path / "forecast.json"
    F.drive.save(p, results, False)
    joined = F.score(root, p, root / "reference.json")
    assert joined["evaluated"] == "as_issued" and joined["errors"]["5"] is None
    assert joined["errors"]["1"]["overlapping_windows"] == 4
    assert joined["approval"] is False
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed forecast"):
        F.score(root, p, Path("missing-poses"))


def test_reference_source_and_clock(sample, tmp_path):
    root, v, records = sample
    p = tmp_path / "forecast.json"
    F.drive.save(p, F.generate(v, records["rates.json"]), False)
    ref = parse(records["reference.json"])
    wrong = tmp_path / "reference.json"
    ref["source"] = v["imu"]
    wrong.write_bytes(canonical(ref))
    with pytest.raises(ValueError, match="reference"):
        F.score(root, p, wrong)
    ref = parse(records["reference.json"])
    ref["readings"][2]["taken_ms"] += 1
    wrong.write_bytes(canonical(ref))
    with pytest.raises(ValueError, match="reference clock"):
        F.score(root, p, wrong)
