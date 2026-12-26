"""Keep the attributed impact on the original body and exact solve clock."""

from base64 import b64decode
from pathlib import Path

import numpy as np
import pytest

from . import scene_record as r, corpus


@pytest.fixture(scope="module")
def restored():
    return r.recreate(15, native=False)


def test_same_pose_and_camera_bytes(restored):
    doc, arrays = restored
    assert doc["clock_ms"] == 20
    assert b64decode(doc["camera"]) == arrays["video"].tobytes()
    parts = {p["id"] for p in doc["fixture"]["parts"]}
    for i, b in enumerate(doc["options"]):
        assert b["slot"] == i
        assert len(b["poses"]) == 101
        assert b["poses"][0] == doc["options"][0]["poses"][0]
        assert b64decode(b["measured"]) == arrays["future"][i].tobytes()
        stamp = int(arrays["first_ms"][i])
        if stamp == 65535:
            assert b["contact"] is None
        else:
            hit = b["contact"]
            assert hit["part"] in parts and not hit["part"].startswith("tire")
            assert hit["ms"] == stamp and stamp % 2 == 0
            assert len(hit["point"]) == 3
            assert hit["n"] > 1.0 and b["peak"] >= hit["n"] - 0.0005
    assert not np.all(arrays["first_ms"] == 65535)


def test_changed_future_is_never_a_matching_replay(restored):
    _, arrays = restored
    r.same(arrays, arrays)
    curve = arrays["path"].copy()
    curve[3, 0, 1] += 1.0e-6
    with pytest.raises(ValueError, match="path"):
        r.same(arrays, dict(arrays, path=curve))
    with pytest.raises(ValueError, match="incomplete"):
        r.same(arrays, {"stamp": True})
    with pytest.raises(ValueError):
        r.pixels(arrays["path"])


def test_source_limit_and_write_replay(tmp_path: Path):
    corpus.build(tmp_path, "dev", 1, native=False)
    sig = r.run(tmp_path, tmp_path, 0, native=False)
    assert r.run(tmp_path, tmp_path, 0, native=False, verify=True) == sig
    with pytest.raises(ValueError):
        r.source_row(tmp_path, 1)
