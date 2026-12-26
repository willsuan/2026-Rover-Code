import pytest
from rover_replay.records import canonical, digest
from . import draw


def test_reserve_and_pilot_never_share_an_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(draw.corpus, "provenance", lambda: dict(v=1))
    assert len({draw.PILOT, draw.SEED, draw.capture.SEED}) == 3
    for part in draw.PARTS:
        cfg = draw.recipe(part, True)
        assert cfg["count"] == 32 and cfg["count"] < draw.recipe(part, False)["count"]
        entry = dict(first=0, count=32, sha256="5" * 64)
        folder = tmp_path / part
        folder.mkdir()
        value = canonical(dict(recipe=cfg, records=[entry]))
        (folder / "index.json").write_bytes(value)
        assert draw.catalog(tmp_path, part, digest(value), pilot=True) == [entry]
        with pytest.raises(ValueError, match="trial"):
            draw.catalog(tmp_path, part, digest(value))
        with pytest.raises(ValueError, match="trial"):
            draw.catalog(tmp_path, part, "a" * 64, pilot=True)
        changed = canonical(dict(recipe=cfg, records=[dict(entry, first=32)]))
        (folder / "index.json").write_bytes(changed)
        with pytest.raises(ValueError, match="order"):
            draw.catalog(tmp_path, part, digest(changed), pilot=True)
    with pytest.raises(ValueError):
        draw.recipe("fit", False)
    with pytest.raises(ValueError):
        draw.produce(draw.capture.SEED, "test", 0)
    with pytest.raises(ValueError):
        draw.produce(draw.PILOT, "test", 32)
