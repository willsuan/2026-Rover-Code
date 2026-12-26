"""Keep the recorded review separate from position and raw sensor exports."""

import json

import numpy as np
import pytest

from rover_replay.records import canonical, digest
from . import profile


def test_measured_errors_only():
    reference = np.array([[0, 0, 0], [5, -3, 8], [8, -6, 9]], float)
    estimate = reference + np.array([[0, 0, 0], [-3, 4, -2], [0, 0, -4]])
    report = {
        "horizontal_m": dict(n=3, max=5, rms=np.sqrt(25 / 3)),
        "absolute_height_m": dict(n=3, max=4, rms=np.sqrt(20 / 3)),
    }
    values = profile.errors(estimate, reference, report)
    assert set(values) == {"H", "V"}
    assert values["H"]["mm"] == [0, 5000, 0]
    assert values["V"]["mm"] == [0, 2000, 4000]
    with pytest.raises(ValueError, match="incomplete"):
        profile.errors(estimate[:-1], reference, report)
    estimate[1, 1] += 0.000001
    with pytest.raises(ValueError, match="disagree"):
        profile.errors(estimate, reference, report)
    for bad in [[], [np.inf], [1e9], [-1]]:
        with pytest.raises(ValueError, match="range"):
            profile.millimeters(bad)


def test_inert_payload_and_checked_source(tmp_path):
    data = {"item": "</script><script>unsafe()</script>"}
    body = profile.html(data).decode()
    assert data["item"] not in body
    block = body.split('id="payload" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    assert json.loads(block) == data
    path = tmp_path / "report.json"
    raw = canonical(data)
    path.write_bytes(raw)
    assert profile.load(path, digest(raw)) == data
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="modified"):
        profile.load(path, digest(raw))
    with pytest.raises(ValueError, match="malformed"):
        profile.load(path, digest(path.read_bytes()))
