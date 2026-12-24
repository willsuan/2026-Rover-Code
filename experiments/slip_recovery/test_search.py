"""Sampling and rendering constraints for the low-progress comparison."""

from __future__ import annotations
import dataclasses
import numpy as np
import pytest
from rover_dynamics import episodes as E
from rover_replay.records import parse, canonical, digest
from . import screen as S, render as R, dataset as D


def traces():
    a = {k: np.zeros((4, *shape), "<f4") for k, shape in E.LAYOUT.items()}
    a["commands"][:, :200] = 0.70
    a["rates"][[0, 1, 2]] = 5.0
    a["pose"][1, :, 0] = np.arange(251) * 0.014
    a["pose"][2, :, 1] = np.arange(251) * 0.014
    return a


def test_spin_requires_traction_command_and_deviating_motion():
    x = traces()
    distance, stopped = S.labels(x)
    assert distance == pytest.approx([2.1, 0.0, 0.0, 0.0], abs=5e-6)
    assert stopped == pytest.approx([3.0, 0.0, 0.0, 0.0])
    x["rates"][:, :51] = 0.0
    x["rates"][:, 201:] = 0.0
    assert np.array_equal(stopped, S.labels(x)[1])
    x["commands"][:] = 0.0
    assert not np.any(S.labels(x))


def test_hash_covers_all_trace_channels():
    x = traces()
    first = S.identify(x, 0)
    for k in x:
        x[k][0].flat[0] += 1
        assert first != S.identify(x, 0)
        x[k][0].flat[0] -= 1
        # Undo in the original precision, including .7 m/s controls.
        x[k] = traces()[k]
        assert first == S.identify(x, 0)


def test_uniform_draw_independent_of_labels_and_no_overlap():
    distance = np.linspace(0.05, 1, 4096)
    stopped = np.abs(np.sin(np.arange(4096)))
    a = S.rank(distance, stopped, n=128, seed=440)
    b = S.rank(distance[::-1], np.zeros(4096), n=128, seed=440)
    assert a["random"] == b["random"] and a["hard"] != b["hard"]
    assert len(set(a["hard"] + a["random"])) == 256
    score = distance + 0.4 * stopped
    left = np.delete(score, a["random"] + a["hard"])
    assert score[a["hard"]].min() >= left.max()
    assert S.rank(distance, stopped, n=128, seed=440) == a


@pytest.mark.parametrize("fault", ["shape", "negative", "nan", "size"])
def test_invalid_sampling(fault):
    d = np.arange(8, dtype=float)
    s = np.zeros_like(d)
    if fault == "shape":
        s = s[:-1]
    if fault == "negative":
        d[0] = -1.0
    if fault == "nan":
        s[-1] = np.nan
    with pytest.raises(ValueError):
        S.rank(d, s, n=5 if fault == "size" else 4, seed=2)


def plan(part):
    return dict(
        part=part,
        count=128,
        pilot=False,
        seed=S.seed(part, False),
        examples={
            k: [dict(original=i + j * 128) for i in range(128)]
            for j, k in enumerate(S.SETS)
        },
    )


def test_choices_blind_to_speed_and_balanced_in_each_training_group():
    for t in S.TRAIN:
        rows = plan(t)
        for i in range(128):
            x = R.choice(rows, f"{t}-hard", i)
            y = R.choice(rows, f"{t}-random", i)
            assert x[1] == y[1] and x[2] != y[2]
        assert all(
            sum(R.choice(rows, f"{t}-hard", i)[1] == v for i in range(128)) == 32
            for v in R.VIEWS
        )
    assert len({S.seed(k, p) for p in (True, False) for k in S.PARTS}) == 16
    with pytest.raises(ValueError):
        R.draw(plan("train1"), "train0-hard", 1)
    with pytest.raises(ValueError):
        R.draw(plan("dev"), "dev-normal", 1, pilot=True)


@pytest.mark.parametrize("i", [0, 127, 128, 255])
def test_changed_rendering_never_changes_drive(i):
    rows = plan("test0")
    variants = [R.draw(rows, f"test0-{k}", i) for k in (*R.VIEWS, *R.EXTRA)]
    m = variants[0].optical.mount
    for x in variants:
        assert x.index == i
        assert x.errors == variants[0].errors and x.texture == variants[0].texture
        assert x.event().scene == variants[0].event().scene
        assert np.array_equal(x.event().actions, variants[0].event().actions)
    assert variants[5].optical.mount.vertical_m == pytest.approx(m.vertical_m + 0.05)
    assert variants[6].optical.mount.pitch == pytest.approx(m.pitch + 0.045)
    assert len(variants[4].dropped) == 8 and len(variants[-1].dropped) == 51


def test_disallow_changed_selection(tmp_path):
    d = tmp_path / "train0"
    d.mkdir()
    test = plan("train0")
    test.update(
        format="slip-search-1",
        scope="synthetic",
        code=digest(R.Path(S.__file__).read_bytes()),
    )
    path = d / "selection.json"
    path.write_bytes(canonical(test))
    assert R.selected(tmp_path, "train0-random", False)[0] == test
    changed = parse(path.read_bytes())
    changed["seed"] += 1
    path.write_bytes(canonical(changed))
    with pytest.raises(ValueError):
        R.selected(tmp_path, "train0-random", False)


def test_repeated_physics_or_photographs_rejected():
    a = D.C.Dataset(
        {}, np.zeros((1, 50, 3)), {"first": "a"}, ("id",), ("frame",), ("normal",)
    )
    other = dataclasses.replace(a, keys={"second": "b"}, identities=("other",))
    with pytest.raises(ValueError, match="camera"):
        D.independent(a, other)
    with pytest.raises(ValueError, match="drive"):
        D.independent(a, dataclasses.replace(other, identities=a.identities))
    with pytest.raises(ValueError, match="duplicate"):
        D.join([a, a])
    with pytest.raises(ValueError):
        D.join([])
