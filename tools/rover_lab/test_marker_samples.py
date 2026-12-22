import cv2 as cv
import numpy as np
import pytest
from perception import post_prism
from perception.post_observation import Rejected
from marker_samples import sampler, contrast_pair, contrast_summary, route_summary


def test_sampling_is_local_and_default_reproduces_default():
    if not hasattr(cv.aruco, "ArucoDetector"):
        pytest.skip("requires ArucoDetector")
    before = post_prism._candidates
    code = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    gray = np.pad(cv.aruco.generateImageMarker(code, 23, 120), 25, constant_values=255)
    p, ids = before(gray)
    with sampler(4):
        other, found = post_prism._candidates(gray)
        assert np.array_equal(found, ids) and np.array_equal(other[0], p[0])
    assert post_prism._candidates is before
    with sampler(8):
        assert post_prism._candidates(gray)[1].tolist() == [23]
        with pytest.raises(Rejected, match="no_marker"):
            post_prism._candidates(gray * 0)
    assert post_prism._candidates is before


def test_negative_and_mismatch_totals():
    rows = contrast_pair((732121, 8))
    assert len(rows) == 10
    report = contrast_summary(rows)
    assert report["controls"] == 8
    assert all(
        report["by_case"]["wrong"][k]["accepted"] == 0
        for k in ("baseline", "candidate")
    )


def test_resampling_unit_is_the_entire_scene():
    def trial(verified):
        return dict(
            result=dict(
                verified=verified,
                fault="none",
                false_green=False,
                contact=False,
                trigger_ms=None,
                resume_ticks=0,
                blind_ticks=0,
            ),
            rejected={},
            ns=[1000],
        )

    rows = [
        dict(seed=i, fault="none", baseline=trial(False), candidate=trial(i == 0))
        for i in (0, 0, 1, 1)
    ]
    report = route_summary(rows)
    assert (
        report["scene_interval"] == [0.0, 1.0]
        and report["change"] == 0.5
        and report["scenes"] == 2
    )
