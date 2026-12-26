"""The array-only reader must not add any candidate or release authority."""

from pathlib import Path
import numpy as np
import pytest
from . import portable


def test_numeric_payload_requires_exact_packed_parameters():
    flat = portable.pack(Path(portable.__file__).with_name("weights") / "policies.npz")
    assert len(flat) == 486 * 4
    with pytest.raises(ValueError):
        portable.Reader(flat[:-1])
    with pytest.raises(ValueError):
        portable.Reader(flat[:-1] + bytes([flat[-1] ^ 1]))
    reader = portable.Reader(flat)
    state = np.zeros(22, np.float32)
    history = np.zeros((12, 6), np.float32)
    markers = np.array([3.0, 0.0], np.float32)
    actions = np.array([[0, 0, 0, 0], [5, 0, 5, 0], [11, 0, 11, 0]], np.float32)
    assert reader.rank(state, history, actions[:0], markers) is None
    out = reader.rank(state, history, actions, markers)
    assert 0 <= out.selected < len(actions)
    assert out.terminal_mm.shape == (3, 2)
    assert out.probabilities.shape == (3, 3)
    assert np.isfinite(out.scores).all()
    assert ((out.probabilities >= 0) & (out.probabilities <= 1)).all()
    for broken in (
        np.full_like(actions, np.nan),
        actions * 3,
        np.tile(actions, (3, 1)),
    ):
        with pytest.raises(ValueError):
            reader.rank(state, history, broken, markers)
    with pytest.raises(ValueError):
        reader.rank(state, history, actions, markers * 6)
    with pytest.raises(ValueError):
        reader.rank(state, history[:5], actions, markers)
