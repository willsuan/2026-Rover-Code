from dataclasses import replace

import numpy as np
import pytest

from .scene import Scene, Patch, Contact, xml
from .snapshot import WHEEL_BODIES, encode, extract, read


def test_snapshot_is_closed_and_matches_export():
    source = read()
    links = source["links"]
    assert len(links) == 11
    assert sum(v["kg"] for v in links.values()) == pytest.approx(36.9693)
    expected = np.array(
        [
            [0.452, 0.465, -0.287],
            [-0.024, 0.465, -0.281],
            [-0.479, 0.465, -0.267],
            [0.456, -0.465, -0.280],
            [-0.020, -0.465, -0.279],
            [-0.473, -0.465, -0.276],
        ]
    )

    def at(k):
        if "parent" not in links[k]:
            return np.zeros(3)
        return at(links[k]["parent"]) + links[k]["xyz"]

    np.testing.assert_allclose([at(k) for k in WHEEL_BODIES], expected, atol=1e-12)
    assert source["wheel"] == {"radius": 0.14, "width": 0.09}
    assert read(encode(source)) == source
    source["links"]["wheel_rear_left"]["kg"] += 1
    with pytest.raises(ValueError):
        read(encode(source))
    with pytest.raises(ValueError):
        extract(b"<robot/>", b"")


def test_standalone_model_text():
    content = xml(Scene())
    assert "file=" not in content
    assert "plugin" not in content and "include" not in content
    assert content.count("<velocity ") == 6
    assert content.count("tire_wheel_") == 6
    assert "tendon=" in content
    assert "tendon=" not in xml(Scene(linkage=False))


@pytest.mark.parametrize(
    "kw",
    [
        {"step_ms": 5},
        {"grip": np.nan},
        {"linkage": 1},
        {"velocity_gain": -1},
        {"payload_kg": float("inf")},
        {"payload_xy": (0.36, 0)},
        {"wheel": "box"},
        {"patches": (Patch(0.2, 0, 0.1, 0.15, 0.3, 0.8),)},
        {"contact": None},
    ],
)
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        replace(Scene(), **kw)


def test_invalid_geometry_and_solver():
    with pytest.raises(ValueError):
        Patch(1, 0, -0.02, 0.15, 0.2, 0.8)
    with pytest.raises(ValueError):
        Contact(lower=0.5, upper=0.1)
