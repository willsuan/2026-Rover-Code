import numpy as np
import pytest

from . import video_audit


def test_zero_vectors_are_not_perfect_feature_matches():
    x = np.zeros((4, 3, 1024), np.float16)
    x[1:, 0, 0] = 1
    y = x.copy()
    y[2, 0, 0] = -1
    y[3, 0, 0] = 0
    y[0, 0, 0] = 1
    scores = video_audit.compare(x, y)
    a = scores["appearance"]
    assert a["minimum"] == -1 and a["cosine"]["mean"] == 0 and a["undefined"] == 2
    b = scores["temporal_difference"]
    assert b["minimum"] is None and b["cosine"] is None and b["undefined"] == 4


def test_feature_timing_matches_the_registered_development_pair():
    x = np.ones((5, 3, 1024), np.float32)
    y = x.astype(np.float16)
    y[0, 2] = 2
    values = video_audit.compare(x, y)
    assert values["appearance"]["rmse"] == 0
    assert values["lateral_difference"]["max_abs"] == 1
    assert values["lateral_difference"]["minimum"] == 1
    with pytest.raises(ValueError):
        video_audit.compare(x, y[:-1])
    with pytest.raises(ValueError):
        video_audit.compare(x, y.astype(np.int32))
    y[1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        video_audit.compare(x, y)
