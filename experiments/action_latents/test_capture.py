"""Check sensor boundaries, independent integration and artifact identity."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import numpy as np
import pytest
import torch

from contact_study import scenarios
from terrain_forecast import fork
from rover_replay.records import canonical

from . import cache, capture, corpus, frozen, observe, render


@pytest.fixture(scope="module")
def example():
    return capture.generate("fit", 0, native=find_spec("_contact_sampling") is not None)


def test_render_does_not_influence_physics(example):
    independent = scenarios.simulate(capture.SEED, "fit", 0, native=False)
    for k in set(independent) & set(capture.OBS):
        np.testing.assert_array_equal(example.observation[k], independent[k])
    for k in set(independent) & set(capture.LABELS):
        np.testing.assert_array_equal(example.outcomes[k], independent[k])
    assert np.any(np.diff(example.observation["video"].astype(int), axis=0))
    assert np.any(np.diff(example.outcomes["future"].astype(int), axis=0))
    assert np.any(example.outcomes["first_ms"] <= 2000)


def test_history_unchanged_under_counterfactual_command():
    base = scenarios.scenario(capture.SEED, "fit", 2)
    world = render.Surface.draw(base.image_seed)
    alt = replace(base, plans=base.plans[::-1].copy())
    _, first, a = capture.history(base, world)
    _, second, b = capture.history(alt, world)
    _, other = fork.start(base, 1)
    np.testing.assert_array_equal(first.state, second.state)
    np.testing.assert_array_equal(first.state, other.state)
    for key in a:
        np.testing.assert_array_equal(
            a[key], b[key][::-1] if key == "plans" else b[key]
        )


def test_signed_rolling_error_and_angle_wrap():
    pos = np.array([[[0, 0, 0], [0.2, 0, 0], [0.5, 0, 0]]])
    angle = np.repeat(np.array([0.0, 0.2, 0.58])[None, :, None], 6, axis=-1)
    np.testing.assert_allclose(
        capture.rolling_error(pos, angle, 1.0), [[0, 0.08]], atol=1.0e-8
    )
    pos[..., 0] *= -1
    pos[..., 2] = [np.pi - 0.001, -np.pi + 0.001, np.pi - 0.001]
    np.testing.assert_allclose(
        capture.rolling_error(pos, angle, 1.0), [[0, 0.08]], atol=1.0e-8
    )


def test_invalid_clock_and_actor_trace_rejected(example):
    bad = example.outcomes.copy()
    bad["first_ms"] = np.full(7, 2302, dtype=np.uint16)
    with pytest.raises(ValueError):
        capture.Example(example.observation, bad).check()
    with pytest.raises(ValueError):
        capture.generate("fit", capture.COUNTS["fit"])
    with pytest.raises(ValueError):
        observe.rigid(np.zeros((7, 1, 2)))
    with pytest.raises(ValueError):
        observe.rigid(np.full((7, 20, 2), np.nan))
    with pytest.raises(ValueError):
        observe.images(example.observation["video"][1:])
    with pytest.raises(ValueError):
        render.directions(8)


def test_rigid_limiting_cases_and_map_support():
    controls = np.full((7, 20, 2), 0.5)
    path, _ = observe.rigid(controls)
    np.testing.assert_allclose(path[:, -1], np.tile([1, 0, 0], (7, 1)), atol=1.0e-7)
    controls[:, :, 0] *= -1
    path, _ = observe.rigid(controls)
    np.testing.assert_allclose(path[:, :, :2], 0)
    terrain = np.ones((2, 48, 52))
    terrain[1] = 0
    np.testing.assert_array_equal(observe.compress_map(terrain), 0)
    terrain[1] = 1
    np.testing.assert_array_equal(observe.compress_map(terrain)[2], 1)


def test_faults_never_rewrite_commands_or_truth(example):
    group = {k: np.stack([v, v]) for k, v in example.observation.items()}
    group["video"][0] = 22
    group["disparity"][0] = 44
    original = {k: v.copy() for k, v in group.items()}
    for kind in cache.FAULTS:
        chosen = group.copy()
        if kind == "no_wheels":
            del chosen["encoder"]
        out = cache.intervene(chosen, kind)
        np.testing.assert_array_equal(out["plans"], group["plans"])
        if kind == "blank":
            assert not np.any(out["video"]) and not np.any(out["disparity"])
        if kind == "wrong_view":
            np.testing.assert_array_equal(out["video"][1], 22)
            np.testing.assert_array_equal(out["disparity"][1], 44)
        if kind == "masked":
            assert not np.any(out["disparity"][:, :, 48:144])
            np.testing.assert_array_equal(out["disparity"][0, :, :48], 44)
    for k in group:
        np.testing.assert_array_equal(group[k], original[k])
    with pytest.raises(ValueError):
        cache.intervene(group, "no_wheels")
    with pytest.raises(ValueError):
        cache.intervene(dict(group, touch=np.zeros(2)), "clean")
    with pytest.raises(ValueError):
        cache.scene_indices(1, "wrong_view")


def test_shards_and_tamper_detected(tmp_path, example, monkeypatch):
    def fake(part, index, *, native):
        return example

    monkeypatch.setattr(corpus, "generate", fake)
    signature = corpus.build(tmp_path, "fit", 3)
    assert corpus.build(tmp_path, "fit", 3, verify=True) == signature
    _, entries, value = corpus.catalog(tmp_path, "fit")
    assert signature == value and len(entries) == 1
    keys = corpus.read(tmp_path, "fit", entries[0], keys=["video", "plans"])
    assert set(keys) == {"video", "plans"}
    path = corpus.artifact(tmp_path, "fit", 0)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        corpus.read(tmp_path, "fit", entries[0])
    with pytest.raises(ValueError):
        corpus.build(tmp_path, "fit", 3)
    stamp = tmp_path / "fit/recipe.json"
    stamp.write_bytes(canonical({"part": "test"}))
    with pytest.raises(ValueError):
        corpus.catalog(tmp_path, "fit")


def test_video_pool_geometry_and_preprocessing(example, tmp_path):
    video = example.observation["video"][None]
    for crop in (True, False):
        assert frozen.preprocess(video, device="cpu", crop=crop).shape == (
            1,
            4,
            3,
            256,
            256,
        )
    left = torch.zeros(2, 2, 16, 16, 1024)
    left[0, :, :, :8] = 2
    left[1, 1] = 2
    out = frozen.pool(left.view(2, 512, 1024))
    torch.testing.assert_close(
        out[:, :, 0], torch.tensor([[1.0, 0.0, 2.0], [1.0, 2.0, 0.0]])
    )
    with pytest.raises(ValueError):
        frozen.pool(out)
    with pytest.raises(ValueError):
        frozen.preprocess(video[:, :1], device="cpu")
    (tmp_path / "model.safetensors").write_bytes(b"unrecognized")
    with pytest.raises(ValueError):
        frozen.check_files(tmp_path)


def test_bundled_history_reader_never_needs_targets(example):
    reference = Path(__file__).with_name("reference")
    reader = observe.Reader.load(reference, native=False)
    x = reader.inspect(**example.observation)
    assert x["risk"].shape == (7,) and x["support"].dtype == bool
    np.testing.assert_array_equal(x["plans"], example.observation["plans"])
    assert np.isfinite(x["timeline"]).all()
    inputs = dict(example.observation)
    del inputs["encoder"]
    absent = reader.inspect(**inputs)
    assert not absent["history"][:, 3:].any()
    np.testing.assert_array_equal(absent["adaptive"], absent["rigid"])
    np.testing.assert_array_equal(absent["paired"], absent["rigid"])
    blocked = reader.inspect(
        **dict(inputs, disparity=np.zeros_like(inputs["disparity"]))
    )
    assert not blocked["support"].any()
