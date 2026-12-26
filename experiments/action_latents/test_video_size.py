import numpy as np
import pytest
from types import SimpleNamespace
from rover_replay.records import canonical, digest
from . import frozen, size_decisions as decisions, video_size as size


def test_full_grid_preserves_the_original_contrasts():
    import torch

    x = np.arange(4 * 60 * 96 * 3, dtype=np.uint8).reshape(4, 60, 96, 3)
    v = size.prepare(x, 256, "cpu")
    assert torch.equal(v, frozen.preprocess(x[None], device="cpu"))
    token = torch.arange(512 * 1024, dtype=torch.float32).view(1, 512, 1024)
    assert torch.equal(size.pool_one(token, 256), frozen.pool(token)[0])
    with pytest.raises(ValueError):
        size.prepare(x.astype(float), 256, "cpu")
    with pytest.raises(ValueError):
        size.pool_one(token, 128)


@pytest.mark.parametrize("side", size.SIDES)
def test_every_grid_keeps_earlier_later_left_right(side):
    import torch

    n = size.grid(side)
    z = torch.zeros(2, n, n, 1024)
    z[0, :, : n // 2] = 2
    z[1, :, n // 2 :] = 6
    features = size.pool_one(z.reshape(1, -1, 1024), side)
    assert torch.all(features[0] == 2)
    assert torch.all(features[1] == 2)
    assert torch.all(features[2] == -2)
    attention = type("VJEPA2RopeAttention", (), {})
    layers = [SimpleNamespace(attention=attention()) for _ in range(24)]
    model = SimpleNamespace(
        encoder=SimpleNamespace(layer=layers),
        config=SimpleNamespace(patch_size=16, tubelet_size=2),
    )
    size.set_grid(model, side)
    assert all(x.attention.grid_size == n for x in layers)
    layers.pop()
    with pytest.raises(ValueError):
        size.set_grid(model, side)
    with pytest.raises(ValueError):
        size.grid(112)


def test_decision_transitions_distinguish_a_hold_from_a_different_path():
    old = np.zeros((3, 7), bool)
    old[:2, 2] = True
    new = np.zeros_like(old)
    new[1:, 2:4] = True
    before = np.array([[2] * 5, [2] * 5, [-1] * 5])
    after = np.array([[-1] * 5, [3] * 5, [2] * 5])
    c = decisions.changes(new, old, after, before)
    assert c == dict(
        starts=3,
        decisions=15,
        added=3,
        removed=1,
        other_choice=15,
        primary_changed=3,
        new_holds=1,
        resumed=1,
    )
    after[1, 3] = 4
    with pytest.raises(ValueError, match="outside"):
        decisions.changes(new, old, after, before)
    with pytest.raises(ValueError):
        decisions.changes(new, old, after.astype("u1"), before)
    with pytest.raises(ValueError):
        decisions.changes(new.astype(float), old, after, before)


def test_relabelled_grid_or_altered_records_are_rejected(tmp_path):
    base = tmp_path / "128"
    base.mkdir()
    raw = b"tiny"
    record = dict(
        version="dev-grid-1",
        side=128,
        source="dev",
        reference="fp32",
        revision=frozen.REVISION,
        precision="fp16-weights",
        features=digest(raw),
    )
    (base / "vectors.f16").write_bytes(raw)
    (base / "identity.json").write_bytes(canonical(record))
    with pytest.raises(ValueError):
        decisions.checked(tmp_path, 128, "dev", "fp32", None)
    with pytest.raises(ValueError):
        decisions.checked(tmp_path, 128, "test", "fp32", None)
