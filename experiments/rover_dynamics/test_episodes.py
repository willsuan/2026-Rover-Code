import numpy as np
import pytest

from .episodes import (
    BLOCK,
    END,
    LAYOUT,
    SPLITS,
    TICKS,
    draw,
    build,
    inventory,
    load_chunk,
    validate,
)


def test_distinct_seed_domains_and_fixed_command_contract():
    identical = draw(37, "fit", 2)
    other = draw(37, "fit", 2)
    assert identical.scene == other.scene
    assert identical.motor == other.motor
    np.testing.assert_array_equal(identical.actions, other.actions)
    assert len(set(SPLITS.values())) == len(SPLITS)
    for split in SPLITS:
        a = draw(37, split, 0)
        b = draw(37, split, 1)
        assert a != b
        assert a.actions.shape == (TICKS, 2)
        assert (a.actions.reshape(-1, BLOCK, 2) == a.actions[::BLOCK, None]).all()
        assert not a.actions[END:].any()
        assert max(map(abs, a.actions.ravel())) <= 0.95
        if split in ("lag", "compound"):
            assert min(a.motor["delay"]) > 5
        if split in ("slippery", "compound"):
            assert a.scene.grip < 0.23
        if split in ("curbs", "compound"):
            assert min(p.height for p in a.scene.patches) >= 0.08
    with pytest.raises(ValueError):
        draw(37, "unknown", 2)


def test_refuse_damaged_or_misaligned_training_arrays():
    rows = {k: np.zeros((1, *shape), dtype="<f4") for k, shape in LAYOUT.items()}
    validate(rows)
    for key, index, value in [
        ("commands", (0, END, 0), 0.3),
        ("commands", (0, 3, 1), 0.1),
        ("normal", (0, 15, 0), -12),
        ("pose", (0, 1, 2), np.nan),
        ("belly", (0, 2), 2),
    ]:
        edited = {**rows, key: rows[key].copy()}
        edited[key][index] = value
        with pytest.raises(ValueError):
            validate(edited)
    with pytest.raises(ValueError):
        validate({**rows, "rates": np.ones((1, 250, 2), dtype="<f4")})


def test_generate_resume_verify_and_reject_changed_trial(tmp_path):
    pytest.importorskip("mujoco")
    args = dict(seed=17, split="fit", count=3, shard=2)
    event = []
    trial = build(tmp_path, **args, progress=lambda *a: event.append(a))
    assert event == [("fit", 2, 3), ("fit", 3, 3)]
    assert build(tmp_path, **args) == build(tmp_path, **args, verify=True) == trial
    recipe, chunks, manifest = inventory(tmp_path, "fit")
    assert recipe["scope"] == "synthetic"
    assert manifest == trial
    assert [v["count"] for v in chunks] == [2, 1]
    b = load_chunk(tmp_path, chunks[1])
    assert np.array_equal(b["commands"][0], draw(17, "fit", 2).actions)
    assert not b["belly"].any()
    assert b["rates"].shape == (1, 251, 6)
    with pytest.raises(ValueError, match="identity"):
        inventory(tmp_path, "test")
    with pytest.raises(ValueError):
        build(tmp_path, **{**args, "seed": 704})
    bad = tmp_path / "episode-0000002.npz"
    bad.write_bytes(bad.read_bytes()[:-1])
    for action in (
        lambda: inventory(tmp_path, "fit"),
        lambda: load_chunk(tmp_path, chunks[1]),
        lambda: build(tmp_path, **args),
    ):
        with pytest.raises(ValueError, match="checksum"):
            action()


def test_stress_interventions_match_every_other_parameter():
    from .episodes import MATCHED
    from dataclasses import replace

    for i in range(12):
        ref, delay, loose, curb, both = [draw(941, k, i) for k in MATCHED]
        for sample in (delay, loose, curb, both):
            assert np.array_equal(ref.actions, sample.actions)
            assert sample.motor["gain"] == ref.motor["gain"]
        assert delay.scene == ref.scene
        assert delay.motor == both.motor
        assert curb.motor == ref.motor == loose.motor
        assert ref.scene == replace(
            loose.scene, grip=ref.scene.grip, patches=ref.scene.patches
        )
        assert ref.scene == replace(curb.scene, patches=ref.scene.patches)
        assert loose.scene.grip == both.scene.grip
        for a, b, c, d in zip(
            ref.scene.patches,
            loose.scene.patches,
            curb.scene.patches,
            both.scene.patches,
            strict=True,
        ):
            assert a == replace(b, friction=a.friction)
            assert a == replace(c, height=a.height)
            assert d == replace(c, friction=b.friction)
