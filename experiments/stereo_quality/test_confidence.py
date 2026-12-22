"""CPU-only tests with explicit rectified geometry and no external data."""

import json
import cv2 as cv
import numpy as np
import pytest

from .archives import FIT, TUNE, HOLD, TRANSFER, SPLITS, prepare as unpack, sha
from .baselines import measure
from .data import Stereo, Images, Labels, pfm
from .matcher import match, Match, MODES, normalize
from .features import features, COLUMNS, conventional
from .policy import inspect, network, probability, POLICIES
from .evaluate import score, area, calibration, top

CALIB = """cam0=[160 0 96; 0 160 60; 0 0 1]
cam1=[160 0 98; 0 160 60; 0 0 1]
doffs=2
baseline=100
width=192
height=120
ndisp=32
"""


def pair(disparity=8):
    rng = np.random.default_rng(2027)
    a = rng.integers(0, 256, (120, 192), np.uint8)
    b = np.zeros_like(a)
    b[:, :-disparity] = a[:, disparity:]
    return Images(Stereo.read(CALIB), a, b)


def test_disjoint_physical_groups():
    assert (len(FIT), len(TUNE), len(HOLD), len(TRANSFER)) == (8, 3, 4, 27)
    groups = {}
    for part, names in SPLITS.items():
        for name in names:
            assert groups.setdefault(area(name, part), part) == part
    assert len(set(FIT + TUNE + HOLD + TRANSFER)) == 42
    assert len({area(q, "transfer") for q in TRANSFER}) == 7


def test_known_archives_only(tmp_path):
    with pytest.raises(ValueError):
        unpack(tmp_path, tmp_path)
    (tmp_path / "MiddEval3-GT0-Q.zip").write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="unexpected archive"):
        unpack(tmp_path, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_axial_reconstruction_and_invalid():
    cam = pair().camera
    assert cam.baseline_m == 0.1
    z = cam.axial(np.array([8.0, 0.0, -1.0, np.nan, np.inf]))
    np.testing.assert_allclose(z[:2], [1.6, 8.0])
    assert np.isnan(z[2:]).all()
    rev = Stereo.read(
        CALIB.replace("160 0 98", "160 0 94").replace("doffs=2", "doffs=-2")
    )
    assert np.isnan(rev.axial(np.array([0.0, 2.0]))).all()
    assert float(rev.axial(10.0)) == 2.0


@pytest.mark.parametrize(
    "before,after",
    [
        ("cam1", "other"),
        ("cam0", "cam1"),
        ("doffs=2", "doffs=0"),
        ("baseline=100", "baseline=0"),
        ("160 0 98", "160 0 198"),
        ("160 0 98", "161 0 98"),
        ("160 60", "160 90"),
        ("160 0 96", "160 2 96"),
        ("ndisp=32", "ndisp=0"),
        ("width=192", "width=191.9"),
        ("doffs=2", "doffs=nan"),
        ("ndisp=32", "ndisp=193"),
    ],
)
def test_calibration_refuses_bad_metadata(before, after):
    with pytest.raises(ValueError):
        Stereo.read(CALIB.replace(before, after, 1))


@pytest.mark.parametrize("endian,field", [("<", "-0.003922"), (">", "1")])
def test_pfm_preserves_native_pixels_and_vertical_axis(endian, field):
    value = np.array([[2.0, np.inf, 0.5], [31.0, 0.0, 1.0]], dtype=np.float32)
    raw = ("Pf\n3 2\n" + field + "\n").encode() + value[::-1].astype(
        endian + "f4"
    ).tobytes()
    np.testing.assert_array_equal(pfm(raw, (2, 3)), value)
    for broken in (
        raw[:-1],
        raw + b"\x00",
        raw.replace(b"Pf", b"PF"),
        raw.replace(b"3 2", b"2 3"),
    ):
        with pytest.raises(ValueError):
            pfm(broken, (2, 3))


@pytest.mark.parametrize("mode", MODES)
def test_contrast_modes_preserve_dimensions(mode):
    a = pair().left
    b = normalize(a, mode)
    assert b.shape == a.shape and b.dtype == np.uint8
    if mode == "rank":
        c = np.zeros((6, 6), dtype=np.uint8)
        c[0, 0] = 1
        assert normalize(c, mode)[0, 0] == 160


@pytest.mark.parametrize("alg", ["bm", "sgbm", "three"])
def test_known_shift_and_features(alg):
    v = pair()
    m = match(v, alg)
    roi = np.s_[15:-15, 40:-15]
    assert np.mean(m.valid[roi]) > 0.995
    assert np.nanmax(np.abs(m.disparity[roi] - 8)) <= 0.25
    assert np.mean(m.error[roi] <= 1.0) > 0.995
    x = features(v, m)
    assert x.shape == (*v.camera.shape, len(COLUMNS))
    assert np.isfinite(x).all()
    assert np.min(x) >= -1e-5 and np.max(x) <= 1.0
    assert set(conventional(x)) == {"cycle", "geometry"}
    assert not np.isfinite(match(v, alg, reciprocal=False).error).any()


def test_invalid_arguments():
    v = pair()
    with pytest.raises(ValueError):
        Images(v.camera, v.left[:, 1:], v.right)
    with pytest.raises(ValueError):
        Images(v.camera, v.left.astype(float), v.right)
    for bad in (True, 15, 17, 300):
        with pytest.raises(ValueError):
            match(v, cap=bad)
    with pytest.raises(ValueError):
        match(v, "unknown")
    with pytest.raises(ValueError):
        normalize(v.left, "bad")
    for err in (-1.0, np.nan):
        a = np.zeros(v.camera.shape, np.float32)
        with pytest.raises(ValueError):
            features(v, Match(a, np.ones_like(a, bool), a + err))


class Fake:
    def __init__(self, value=0.75, expand=0):
        self.value = value
        self.expand = expand
        self.sizes = []

    def setInput(self, x):
        self.sizes.append(len(x))

    def forward(self):
        return np.full((self.sizes[-1] + self.expand, 1), self.value, np.float32)


def test_tiling_and_strict_output_checks():
    x = np.ones((300, 500, len(COLUMNS)), np.float32)
    net = Fake()
    assert np.all(probability(net, x) == 0.75)
    assert net.sizes == [65536, 65536, 18928]
    for f in (Fake(np.nan), Fake(-0.01), Fake(1.1), Fake(expand=-1)):
        with pytest.raises(ValueError):
            probability(f, x)
    with pytest.raises(ValueError):
        probability(net, x[:, :, :-1])


@pytest.mark.parametrize("mode", POLICIES)
def test_missing_matches_stay_missing(mode):
    v = pair()
    meta = {"thresholds": {mode: 0.7}}
    ok = inspect(v, mode, Fake(), meta)
    assert ok.accepted.any()
    assert np.isnan(ok.axial_m[~ok.accepted]).all()
    assert np.all(ok.reliability[~ok.accepted] == 0)
    assert np.median(ok.axial_m[ok.accepted]) == pytest.approx(1.6, abs=0.02)
    rejected = inspect(v, mode, Fake(0.69), meta)
    assert not rejected.accepted.any() and np.isnan(rejected.axial_m).all()


def test_check_before_onnx_load(tmp_path, monkeypatch):
    f = tmp_path / "confidence.onnx"
    f.write_bytes(b"fixture")
    obj = dict(
        scope="offline-stereo-confidence",
        features=list(COLUMNS),
        model=sha(f),
        thresholds={"block": 0.5, "semi": 0.6},
    )
    monkeypatch.setattr(cv.dnn, "readNetFromONNX", lambda path: Fake())
    for changes in (
        {},
        {"model": "bad"},
        {"features": ["other"]},
        {"thresholds": {"block": 0.0}},
        {"scope": "bad"},
    ):
        (tmp_path / "confidence.json").write_text(json.dumps(obj | changes))
        if changes:
            with pytest.raises(ValueError):
                network(tmp_path)
        else:
            assert network(tmp_path)[1] == obj


def test_denominators_and_threshold():
    v = pair()
    d = np.full(v.camera.shape, 8.0, np.float32)
    pred = d.copy()
    pred[:12] = np.nan
    pred[12:24] = 9.0
    pred[24:36] = 10.0
    visible = np.ones_like(d, bool)
    cycle = np.zeros_like(d)
    cycle[:12] = np.inf
    cycle[24:36] = 2.0
    m = Match(pred, np.isfinite(pred), cycle)
    ref = Labels(d, visible, visible)
    counts = measure(m, ref)["visible"]
    assert counts["raw"]["coverage"] == pytest.approx(0.9)
    assert counts["raw"]["bad_px"] == pytest.approx(1.0 / 9)
    assert counts["consistency"]["correct_fraction"] == pytest.approx(0.8)
    p = (cycle < 1).astype(np.float32)
    scores = {k: p for k in ("cycle", "geometry", "learned")}
    metrics = score(v, ref, m, scores, 0.5, visible)
    assert metrics["raw"]["bad_10pct"] == pytest.approx(1.0 / 9)
    assert metrics["learned"]["coverage"] == pytest.approx(0.8)
    assert metrics["learned"]["bad_px"] == 0.0
    assert (
        metrics["matched"]["70"]["learned"]["coverage"]
        == round(0.70 * int(m.valid.sum())) / d.size
    )
    assert metrics["matched"]["70"]["learned"]["bad_px"] == 0.0
    assert metrics["calibration"]["ece"] == 0.0
    assert calibration(np.array([0.0, 1.0]), np.array([1.0, 0.0]))["brier"] == 1.0
    with pytest.raises(ValueError):
        top(np.array([np.nan]), 1)


@pytest.mark.parametrize("mode", POLICIES)
def test_probability_cannot_reinstate_a_failed_consistency_check(mode):
    from .policy import screen

    v = pair()
    original = screen(v, mode)
    meta = {"thresholds": {mode: 0.85}}
    accepted = screen(v, mode, (Fake(0.99), meta))
    np.testing.assert_array_equal(accepted.axial_m, original.axial_m)
    assert original.accepted.any()
    assert np.isnan(screen(v, mode, (Fake(0.8), meta)).axial_m).all()
