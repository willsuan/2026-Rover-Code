"""Independent labels, changed layouts and availability for floor motion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import numpy as np
import cv2
import pytest
from rover_replay.records import parse, canonical, digest
import floor_motion as F
import make_visual_fixture as fixture
from ground_motion import profile as P


def raw(x):
    return canonical(x) + b"\n"


@pytest.fixture(scope="module")
def short():
    cv2.setNumThreads(1)
    return fixture.specimen(357, "clean", "none", blocks=5)


def test_short_unlabeled_and_cold_process(tmp_path, short):
    files = dict(short)
    ref = files.pop("reference.json")
    fixture.write(tmp_path, files)
    summary = F.review(tmp_path)
    assert summary["comparison_winner_on_development"] == "dual"
    assert summary["uncertainty"] == {"mono": None, "dual": None}
    assert summary["profile"] == P.PROFILE and not summary["hardware_authorized"]
    assert set(summary["blocks"][0]["observer"]) == {"local", "ground", "mono", "dual"}
    for k in ("mono", "dual"):
        assert all(v["observer"][k]["available"][0] for v in summary["blocks"])
    test_code = """
import sys
sys.path.insert(0,sys.argv[1])
from pathlib import Path
import floor_motion
from rover_replay.records import canonical
data=floor_motion.review(Path(sys.argv[2]))
assert not set(sys.modules).intersection({'torch','mujoco','visual_motion.scene','ground_motion.train','ground_motion.corpus','rclpy'})
Path(sys.argv[3]).write_bytes(canonical(data)+b'\\n')
"""
    path = tmp_path / "review.json"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            test_code,
            str(Path(F.__file__).parent),
            str(tmp_path),
            str(path),
        ],
        check=True,
    )
    assert path.read_bytes() == raw(summary)
    score = F.score(tmp_path, path.read_bytes(), ref)
    assert all("covered" not in m for m in score["methods"].values())
    assert score["review"] == digest(path.read_bytes())
    with pytest.raises(ValueError, match="different ground replay"):
        F.score(tmp_path, raw(dict(summary, missing=5)), ref)
    with pytest.raises(ValueError, match="reference"):
        F.score(tmp_path, raw(summary), raw(dict(parse(ref), source=summary["camera"])))
    with pytest.raises(ValueError, match="profile"):
        P.decode(P.PATH.read_bytes() + b" ")


def test_no_encoder_input(tmp_path, short):
    six = fixture.specimen(357, "clean", "six", blocks=5)
    fixture.write(tmp_path / "drive", short)
    fixture.write(tmp_path / "feedback", six)
    a = F.review(tmp_path / "drive")
    b = F.review(tmp_path / "feedback")
    assert (a["recorded_layout"], b["recorded_layout"]) == ("none", "six")
    assert a["observer_layout"] == b["observer_layout"] == "none"

    # The separate rate reader uses the declared layout. Its difference
    # from the shared body gyro must stay diagnostic, outside the models.
    def fields(report):
        return [
            {k: v for k, v in row.items() if k != "turn_difference_radps"}
            for row in report["blocks"]
        ]

    assert fields(a) == fields(b)
    assert any(
        x["turn_difference_radps"] != y["turn_difference_radps"]
        for x, y in zip(a["blocks"], b["blocks"], strict=True)
    )


def test_cannot_accept_changed_declaration_or_stale_pixels(tmp_path, short):
    change = parse(short["body.json"])
    change["body_from_optical"][2][3] += 0.01
    fixture.write(tmp_path / "rig", {**short, "body.json": raw(change)})
    with pytest.raises(ValueError, match="nominal"):
        F.review(tmp_path / "rig")
    fixture.write(
        tmp_path / "image",
        {**short, "frames/exposure-0004.npz": short["frames/exposure-0003.npz"]},
    )
    with pytest.raises(ValueError, match="payload"):
        F.review(tmp_path / "image")


def test_missing_pair_breaks_both_displacements(tmp_path, short):
    change = parse(short["body.json"])
    manifest = parse(short["frames/run.json"])
    manifest["observations"].pop(3)
    change["pairs"][3] = None
    change["camera_sha256"] = digest(raw(manifest))
    fixture.write(
        tmp_path, {**short, "body.json": raw(change), "frames/run.json": raw(manifest)}
    )
    a = F.review(tmp_path)
    assert a["missing_by_mode"] == {"mono": 2, "dual": 2}
    for i, step in enumerate(a["blocks"]):
        readings = step["observer"]
        for mode in ["mono", "dual"]:
            if i in (2, 3):
                assert not any(readings[mode]["available"])
                assert tuple(readings[mode]["velocity"]) == tuple(
                    readings["local"]["velocity"]
                )
                assert readings["ground"]["velocity"] == readings["local"]["velocity"]
            else:
                assert any(readings[mode]["available"])


def test_blind_endpoints_and_separate_score(tmp_path):
    data = fixture.specimen(357, "blind", "none")
    labels = data.pop("reference.json")
    fixture.write(tmp_path, data)
    a = F.review(tmp_path)
    assert a["missing"] == a["intervals"] == 50
    score = F.score(tmp_path, raw(a), labels)
    for mode in ["mono", "dual"]:
        estimate = a["uncertainty"][mode]
        assert estimate["group"] == "loss"
        assert estimate["scope"] == "synthetic-calibration"
        assert estimate["missing"] == 50
        assert estimate["calibration_count"] == 32
        m = score["methods"][mode]
        assert m["end_m"] == pytest.approx(score["methods"]["local"]["end_m"], abs=1e-7)
        assert not any(m["covered"].values())


@pytest.mark.parametrize(
    ("miss", "strength", "label"),
    [(5, 0.95, "loss"), (4, 0.9, "coherent"), (4, 0.54, "other")],
)
def test_group_and_no_finite_cut(miss, strength, label):
    limits = P.load().limits["dual"]

    def sample(i):
        g = np.zeros(19)
        if i >= miss:
            g[[0, 18]] = 1.0, strength
        return SimpleNamespace(
            ground=g, estimated_error_mps=0.1, available=(i >= miss, False)
        )

    items = [sample(i) for i in range(50)]
    value = P.uncertainty(limits, items)
    assert value["group"] == label and value["scale_m"] == pytest.approx(0.5)
    assert value["conditional_m"] == pytest.approx(0.5 * limits["bins"][label]["cut"])
    limits["bins"][label].update(cut=None, n=18)
    assert P.uncertainty(limits, items)["conditional_m"] is None
    assert P.uncertainty(limits, items + [sample(51)]) is None
    items[1].estimated_error_mps = float("nan")
    with pytest.raises(ValueError):
        P.uncertainty(limits, items)
