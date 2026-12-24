"""The runner should never count an incomplete or changed run as passing."""

import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import pytest

from . import check as c


def write(path, names=("item",), skip="", failure=False):
    suite = ET.Element("testsuite")
    for name in names:
        case = ET.SubElement(suite, "testcase", name=name)
        if skip:
            ET.SubElement(case, "skipped", message=skip)
        if failure:
            ET.SubElement(case, "failure")
    ET.ElementTree(suite).write(path)


def test_environment(tmp_path, monkeypatch):
    for name in ("DRIVE_TABLES", "PYTHONPATH", "PYTEST_ADDOPTS", "ROS_VERSION"):
        monkeypatch.setenv(name, "stale")
    e = c.setup(tmp_path, False)
    assert "DRIVE_TABLES" not in e and "PYTEST_ADDOPTS" not in e
    assert (
        "stale" not in e["PYTHONPATH"]
        and str(tmp_path / "build") not in e["PYTHONPATH"]
    )
    assert all(e[k] == "1" for k in c.THREADS)
    with pytest.raises(ValueError):
        c.setup(tmp_path, False, tmp_path)
    e = c.setup(tmp_path, True, tmp_path)
    assert e["DRIVE_TABLES"] == str(tmp_path.resolve())
    for k in c.MODULES:
        assert str(tmp_path / "build" / k) in e["PYTHONPATH"]


def test_failure_and_missing_native(tmp_path):
    p = tmp_path / "t.xml"
    for n in ((), ("item",)):
        write(p, n, failure=True)
        with pytest.raises(ValueError):
            c.junit(p)
    write(p, c.NATIVE_TESTS)
    assert c.junit(p, native=True)["passed"] == len(c.NATIVE_TESTS)
    write(p, c.NATIVE_TESTS - {"motion"})
    with pytest.raises(ValueError):
        c.junit(p, native=True)


def test_skip_policy(tmp_path):
    p = tmp_path / "t.xml"
    write(p, skip="no library")
    with pytest.raises(ValueError):
        c.junit(p, full=True)
    write(p, ["test_public_tables_when_supplied[a]"], "optional DRIVE logs")
    assert len(c.junit(p, full=True)["skipped"]) == 1
    with pytest.raises(ValueError):
        c.junit(p, full=True, tables=True)
    with pytest.raises(ValueError):
        c.junit(p)


def test_refuse_reused_and_tracked_paths(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        c.run(SimpleNamespace(profile="smoke", out=c.ROOT / "tools/offline/test-out"))
    with pytest.raises(FileExistsError):
        c.run(SimpleNamespace(profile="smoke", out=tmp_path, jobs=2, tables=None))


def test_receipt_binding(tmp_path):
    p = tmp_path / "python.xml"
    write(p)
    log = tmp_path / "python.log"
    log.write_text("test")
    record = dict(
        format="offline-check-1",
        profile="smoke",
        tables=False,
        native=None,
        python=c.junit(p),
        stages={"python": dict(log=c.sha(log))},
    )
    (tmp_path / "report.json").write_text(json.dumps(record))
    assert c.audit(tmp_path) == record
    write(p, ["other"])
    with pytest.raises(ValueError, match="summary"):
        c.audit(tmp_path)
    log.write_text("different")
    with pytest.raises(ValueError, match="log"):
        c.audit(tmp_path)


def test_collection_reason_cannot_hide_another_skip(tmp_path):
    p = tmp_path / "report.xml"
    name = "ros2_ws.src.rover_replay.test.test_nav_codec"
    body = "Skipped: requires ROS 2 navigation types"
    for key, note in ((name, "other reason"), ("another.module", body), (name, body)):
        write(p, [key], "collection skipped")
        xml = ET.parse(p)
        xml.find(".//skipped").text = note
        xml.write(p)
        if key != name or note != body:
            with pytest.raises(ValueError, match="unexpected skipped"):
                c.junit(p, full=True)
        else:
            assert (
                c.junit(p, full=True)["skipped"][0]["reason"]
                == "requires ROS 2 navigation types"
            )
