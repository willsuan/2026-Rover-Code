"""Small checks for the integrity of the standalone development review."""

from types import SimpleNamespace

import numpy as np
import pytest

from rover_replay.records import digest
from . import illustrate as view


def test_selection_files_and_rejection(tmp_path):
    root = view.portable.ROOT / "locks"
    assert digest((root / "views.json").read_bytes()) == view.GENERATOR_FILE
    assert digest((root / "primary.json").read_bytes()) == view.portable.PRIMARY
    out = tmp_path / "scenes"
    out.mkdir()
    for i in view.rec.SCENES:
        (out / f"start-{i}.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="regenerated"):
        view.seal(tmp_path)
    assert not (tmp_path / "scenes.json").exists()
    (tmp_path / "scenes.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="manifest"):
        list(view.scenes(tmp_path))
    (tmp_path / "dev.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="development report"):
        view.load_forecasts(tmp_path)


def test_spread_uses_both_horizontal_coordinates():
    models = {
        k: SimpleNamespace(state=np.zeros((1, 7, 4, 5)))
        for k in ("sadl", "second", "third", "ensemble")
    }
    models["second"].state[..., :2] = [0.03, -0.04]
    models["third"].state[..., :2] = [-0.03, 0.04]
    models["sadl"].state[..., 2] = 1.25
    expected = np.full((7, 4), np.sqrt(2 / 3) * 0.05)
    models["ensemble"].scale = expected[None] + 0.02
    np.testing.assert_allclose(view.variability(models, 0), expected)
    models["ensemble"].scale[0, 1, 2] += 0.003
    with pytest.raises(ValueError, match="scale"):
        view.variability(models, 0)


def test_scenes_only_use_the_exact_forecasts(monkeypatch, tmp_path):
    h = "a" * 64
    body = dict(
        video=np.zeros((4, 60, 96, 3), dtype=np.uint8),
        future=np.zeros((7, 4, 15, 24, 3), dtype=np.uint8),
        plans=np.zeros((7, 20, 2)),
        path=np.zeros((7, 20, 3)),
        first_ms=np.full(7, 65535),
    )
    truth = dict(
        stamp=body["first_ms"][None],
        contact=np.zeros((1, 7), dtype=bool),
        physical=body["path"][None, :, 4::5],
    )
    card = dict(
        index=0,
        source=h,
        shard=h,
        camera=view.rec.pixels(body["video"]),
        options=[
            dict(
                slot=k,
                poses=[[0]] * 101,
                contact=None,
                commands=body["plans"][k].tolist(),
                path=body["path"][k].tolist(),
                measured=view.rec.pixels(body["future"][k]),
            )
            for k in range(7)
        ],
    )
    monkeypatch.setattr(view.rec, "source_row", lambda *args: (h, h, body))
    view.confirm(card, tmp_path, truth, h)
    body["future"][3, 0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="unaligned"):
        view.confirm(card, tmp_path, truth, h)
    body["video"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="exposure"):
        view.confirm(card, tmp_path, truth, h)
