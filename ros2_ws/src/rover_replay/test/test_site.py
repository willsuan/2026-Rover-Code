import json
from concurrent.futures import ThreadPoolExecutor
import pytest

from rover_replay.site.archive import prepare, publish, read, _plan, _asset, _manifest
from rover_replay.site.fixture import visit
from rover_replay.site.report import html
from rover_replay.records import canonical, digest
from rover_replay.site.quality import delta


def test_originals_panorama_and_idempotence(tmp_path):
    source = tmp_path / "input"
    out = tmp_path / "archive"
    visit(source, 511, 1)
    record = prepare(source)
    assert record.manifest["complete"] and "panorama" in record.assets
    assert record.assets["detail"] == (source / "detail.png").read_bytes()
    with pytest.raises(InterruptedError):
        publish(out, record, interrupt_after=len(list(_plan(out, record))) - 1)
    with pytest.raises(FileNotFoundError):
        read(out, "virtual-511", "station-1")
    assert publish(out, record)
    assert not publish(out, record)
    restored = read(out, "virtual-511", "station-1")
    assert restored == record
    assert delta(359, 1) == 2
    page = html([restored])
    assert b"data:image/jpeg" in page and restored.fingerprint.encode() in page
    with pytest.raises(ValueError):
        html([record, record])


@pytest.mark.parametrize(
    "fault,flag",
    [
        ("blur", "detail.low_detail"),
        ("clipped", "detail.exposure"),
        ("scale", "detail.missing_scale"),
        ("missing", "east.missing"),
        ("heading", "north.heading_disagreement"),
        ("gap", "ambient.missing"),
        ("datum", "fix.datum"),
        ("long", "fix_age"),
        ("unit", "ambient.ambient_reading"),
        ("short", "panorama.incomplete"),
        ("unknown", "ambient.ambient_reading"),
    ],
)
def test_keep_and_mark_incomplete(tmp_path, fault, flag):
    visit(tmp_path, 9, 1, fault=fault)
    r = prepare(tmp_path)
    assert not r.manifest["complete"] and flag in r.manifest["flags"]
    assert flag.encode() in html([r])
    if fault in ("heading", "missing", "short"):
        assert "panorama" not in r.assets


@pytest.mark.parametrize("fault", ["cross", "clock"])
def test_identity_isolation(tmp_path, fault):
    visit(tmp_path, 99, 1, fault=fault)
    with pytest.raises(ValueError, match="cross_site"):
        prepare(tmp_path)


def test_no_reidentifying_photo(tmp_path):
    a, b, out = tmp_path / "one", tmp_path / "two", tmp_path / "store"
    visit(a, 114, 1)
    info = visit(b, 114, 2)
    publish(out, prepare(a))
    raw = (a / "west.png").read_bytes()
    (b / "west.png").write_bytes(raw)
    with pytest.raises(ValueError, match="source_digest"):
        prepare(b)
    next(c for c in info["captures"] if c["role"] == "west")["sha256"] = digest(raw)
    (b / "site.json").write_bytes(canonical(info))
    with pytest.raises(ValueError, match="immutable artifact conflict"):
        publish(out, prepare(b))
    with pytest.raises(FileNotFoundError):
        read(out, "virtual-114", "station-2")


def test_no_post_check_changes(tmp_path):
    visit(tmp_path, 97, 1)
    rec = prepare(tmp_path)
    rec.manifest["flags"].append("new")
    with pytest.raises(ValueError):
        publish(tmp_path / "out", rec)


def test_reader_verifies_claims_and_bytes(tmp_path):
    visit(tmp_path, 92, 1)
    rec = prepare(tmp_path)
    for kind in ("blob", "manifest"):
        out = tmp_path / kind
        publish(out, rec)
        if kind == "blob":
            _asset(out, rec.manifest["assets"]["north"]["sha256"]).write_bytes(
                b"corrupt"
            )
        else:
            p = _manifest(out, rec.manifest)
            data = json.loads(p.read_bytes())
            data["complete"] = not data["complete"]
            p.write_bytes(canonical(data))
        with pytest.raises(ValueError):
            read(out, "virtual-92", "station-1")


def test_independent_revisions_and_duplicate_triggers(tmp_path):
    out = tmp_path / "store"
    for i in (1, 2):
        visit(tmp_path / str(i), 722, 2, revision=i)
        r = prepare(tmp_path / str(i))
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(lambda _: publish(out, r), range(2))) == [
                False,
                True,
            ]
        assert read(out, "virtual-722", "station-2", i) == r
    assert len(list(out.rglob("manifest.json"))) == 2


def test_missing_accuracy_preserves_original_bytes_and_flags(tmp_path):
    info = visit(tmp_path, 8, 1)
    path = tmp_path / "fix.json"
    raw = json.loads(path.read_bytes())
    del raw["values"]["horizontal_accuracy_m"]
    path.write_bytes(canonical(raw))
    next(x for x in info["captures"] if x["role"] == "fix")["sha256"] = digest(
        path.read_bytes()
    )
    (tmp_path / "site.json").write_bytes(canonical(info))
    rec = prepare(tmp_path)
    assert not rec.manifest["complete"]
    assert "fix.missing_horizontal_accuracy_m" in rec.manifest["flags"]
    assert rec.assets["fix"] == canonical(raw)
