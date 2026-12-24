"""Only intact, complete instrument captures may become valid messages."""

import pytest
from rover_replay.site.archive import prepare, publish, Record
from rover_replay.site.fixture import visit
from rover_replay.instrument_exchange import inspect, native


def make(root, fault="none"):
    src = root / "source"
    visit(src, 741, 1, fault=fault)
    return prepare(src)


def test_capture_identity_and_native_codec(tmp_path):
    r = make(tmp_path)
    publish(tmp_path, r)
    a = inspect(tmp_path, "virtual-741", "station-1")
    x = a["reading"]
    assert x["observation_id"] == r.manifest["captures"]["ambient"]["capture"]
    assert x["raw_artifact_key"] == a["raw"]["ambient"]
    assert a["raw"]["fix"] == r.manifest["captures"]["fix"]["sha256"]
    assert x["sample_id"] == r.manifest["subject"]
    assert x["standard_uncertainty"] == 0.25 and x["unit"] == "degC"
    assert not x["header"]["frame_id"] and a["native_bytes"] is None
    with pytest.raises(FileNotFoundError):
        inspect(tmp_path, "virtual-741", "station-2")


def test_codec(tmp_path):
    pytest.importorskip("rover_interfaces.msg")
    r = make(tmp_path)
    publish(tmp_path, r)
    a = inspect(tmp_path, "virtual-741", "station-1", cdr=True)
    assert a["native_bytes"] == native(a["reading"]) > 64
    from rover_replay.site.ambient_fixture import packet

    src = tmp_path / "calibrated"
    visit(src, 743, 1, ambient_packet=packet(743, 1))
    publish(tmp_path, prepare(src))
    b = inspect(tmp_path, "virtual-743", "station-1", cdr=True)
    assert b["native_bytes"] == native(b["reading"]) > 64
    assert 0 < b["reading"]["standard_uncertainty"] < 0.2


@pytest.mark.parametrize(
    "fault", ["gap", "unknown", "unit", "datum", "long", "missing"]
)
def test_incomplete_never_invents_scalar(tmp_path, fault):
    r = make(tmp_path, fault)
    publish(tmp_path, r)
    a = inspect(tmp_path, "virtual-741", "station-1", cdr=True)
    assert a["flags"] and a["reading"] is None and a["native_bytes"] is None


def test_reject_even_internally_rehashed_bad_manifest(tmp_path):
    r = make(tmp_path)
    r.manifest["quality"]["ambient"]["values"]["value"] += 5
    publish(tmp_path, Record(r.manifest, r.assets))
    with pytest.raises(ValueError, match="instrument manifest"):
        inspect(tmp_path, "virtual-741", "station-1")
