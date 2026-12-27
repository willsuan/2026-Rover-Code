"""Integration checks using the replay package's inert landscape fixtures."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.science_review import receipt


@pytest.fixture
def store(tmp_path, monkeypatch):
    src = Path(receipt.__file__).resolve().parents[2] / "ros2_ws" / "src"
    for package in ("rover_replay", "perception"):
        monkeypatch.syspath_prepend(str(src / package))
    from rover_replay.site import archive, fixture, ambient_fixture

    root = tmp_path / "archive"

    def make(revision=1, fault="none"):
        source = tmp_path / f"input-{revision}"
        fixture.visit(
            source,
            702,
            1,
            revision=revision,
            fault=fault,
            # The calibrated fixture represents one immutable logger event.
            ambient_packet=ambient_fixture.packet(702, 1) if revision == 1 else None,
        )
        record = archive.prepare(source)
        archive.publish(root, record)
        return record

    return root, make


def args(root, revision):
    return [str(root), "virtual-702", "station-1", "--revision", str(revision)]


def test_revisions_are_exact_and_archive_unchanged(store):
    root, make = store
    first = make(1, "missing")
    second = make(2)
    assert first.fingerprint != second.fingerprint

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}

    before = snapshot()

    def run(revision):
        completed = subprocess.run(
            [sys.executable, "-B", receipt.__file__, *args(root, revision)],
            cwd=root.parent,
            capture_output=True,
            check=True,
        )
        assert not completed.stderr
        return completed.stdout

    output = run(1)
    assert output == run(1)
    assert json.loads(output) == {
        "schema": "rover-site-receipt-v1",
        "run": "virtual-702",
        "site": "station-1",
        "revision": 1,
        "epoch": 11,
        "subject": "tile-1",
        "fingerprint": first.fingerprint,
        "flags": ["east.missing", "panorama.incomplete"],
    }
    other = json.loads(run(2))
    assert other["revision"] == 2 and other["fingerprint"] == second.fingerprint
    assert other["flags"] == []
    assert snapshot() == before


@pytest.mark.parametrize("damage", ["manifest", "claim", "asset", "missing"])
def test_no_receipt_if_integrity_check_fails(store, capsys, damage):
    root, make = store
    record = make()
    digest = record.manifest["assets"]["north"]["sha256"]
    run = root / "runs" / "virtual-702"
    if damage == "manifest":
        manifest = run / "visits" / "station-1" / "1" / "manifest.json"
        manifest.write_text("{}")
    elif damage == "claim":
        (run / "claims" / "run.json").write_text("{}")
    elif damage == "asset":
        (root / "assets" / digest[:2] / digest).write_bytes(b"damaged")
    else:
        # A different committed revision is never a fallback.
        make(3)
    with pytest.raises(SystemExit) as exc:
        receipt.main(args(root, 2 if damage == "missing" else 1))
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert not captured.out and captured.err
    assert str(root) not in captured.err


@pytest.mark.parametrize(
    "suffix",
    [[], ["--revision", "1", "--revision", "2"], ["--revision", "1_0"]],
)
def test_ambiguous_revision_is_rejected(tmp_path, suffix, capsys):
    with pytest.raises(SystemExit) as exc:
        receipt.main(args(tmp_path, 1)[:3] + suffix)
    assert exc.value.code == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize("revision", [True, 0, -1, 1.0, 2**53])
def test_revision_must_be_exact_browser_integer(store, revision):
    root, _ = store
    with pytest.raises(ValueError):
        receipt.receipt(root, "virtual-702", "station-1", revision)
    assert not root.exists()


def test_large_epoch_cannot_be_silently_rounded(store, tmp_path):
    from rover_replay.site import archive, fixture

    root, _ = store
    source = tmp_path / "large-epoch"
    metadata = fixture.visit(source, 702, 1)
    metadata.update(epoch=2**53 + 1, captures=[])
    (source / "site.json").write_text(json.dumps(metadata))
    archive.publish(root, archive.prepare(source))
    with pytest.raises(ValueError):
        receipt.receipt(root, "virtual-702", "station-1", 1)
