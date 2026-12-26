"""Exact output and camera-scope checks independent of the timing run."""

from copy import deepcopy
from dataclasses import replace
import sys
import subprocess
import cv2 as cv
import numpy as np
import pytest
from grasp_revisit import recording
from grip_recourse.demo import capture
from rover_replay.records import canonical

from . import reader as K, study as S


@pytest.fixture(scope="module")
def dev():
    cv.setNumThreads(1)
    item = S.T.T.fixture("matched", 0)
    views = S.T.cameras(item, "matched")["nominal"]
    return views, K.E.Readers.load()


def test_every_release_estimate_matches(dev, tmp_path):
    views, b = dev
    q = np.array([4.0, -2.0])
    result, _ = S.compare(views, b, q, 0, verify=True)
    assert result["grip"]["proposed"]
    capture(tmp_path, views, False)
    assert canonical(K.review(tmp_path, q)) == canonical(K.R.review(tmp_path, q))


def test_only_the_selected_color_head_is_exposed(dev):
    views, b = dev
    pair = recording.prepare(*views).initial
    rgb, z = views[1][:, :5], views[2][:, :5]
    screen = b.bundle.readers[2]
    original = screen.observe(pair, rgb, z)
    reduced = K.color_only(screen, pair, rgb, z)
    assert np.array_equal(original.obstacles("color"), reduced.obstacles("color"))
    assert np.array_equal(original.active["color"], reduced.active["color"])
    assert not reduced.active["color"].flags.writeable
    with pytest.raises(ValueError):
        reduced.obstacles("range")


def test_reuse_requires_the_complete_evidence(dev):
    views, b = dev
    pair = recording.prepare(*views).initial
    request = K.Request(b.bundle.readers[2], color=True)
    rgb, z = views[1][:, :5].copy(), views[2][:, :5].copy()
    first = request.observe(pair, rgb, z)
    assert request.observe(pair, rgb.copy(), z.copy()) is first
    rgb[0, 0, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="changed camera"):
        request.window(5, rgb, z)
    second = request.observe(pair, rgb, z)
    assert second is not first
    a, b = np.argwhere(np.isfinite(z[1, 0]))[0]
    z[1, 0, a, b] += 1e-6
    assert request.observe(pair, rgb, z) is not second
    z[1, 0, a, b] = np.inf
    with pytest.raises(ValueError):
        request.observe(pair, rgb, z)


def test_invalid_records_do_not_supply_a_proposal(dev):
    (spec, rgb, z), b = dev
    unchanged = K.observe(spec, rgb, z, b)
    modified = deepcopy(spec)
    modified["frames"][0][3]["seq"] = 0
    with pytest.raises(ValueError):
        K.observe(modified, rgb, z, b)
    repeated = z.copy()
    color = rgb.copy()
    repeated[0, 0] = z[0, 1]
    color[0, 0] = rgb[0, 1]
    with pytest.raises(ValueError):
        K.observe(spec, color, repeated, b)
    S.same(unchanged, K.observe(spec, rgb, z, b))


def test_byte_comparison_rejects_one_ulp_changes(dev):
    views, b = dev
    scene = K.observe(*views, b)
    changed = scene.state.copy()
    changed[0] = np.nextafter(changed[0], np.float32(0.5))
    with pytest.raises(ValueError, match="numeric"):
        S.same(scene, replace(scene, state=changed))


def test_reader_has_no_training_requirement():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from camera_runtime import reader; reader.E.Readers.load(); assert 'torch' not in sys.modules",
        ],
        check=True,
    )
