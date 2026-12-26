import numpy as np
import pytest
import torch
from .. import corpus, portable
from ..missing_rates import response
from . import dataset, design, memory, pad, predict, train


def model():
    rng = np.random.default_rng(814)
    return response.Family(
        rng.normal(size=(18, 7)) * 0.1, rng.normal(size=(18, 7, 24)) * 0.003
    )


def sample():
    v = np.repeat([0.6, 0.72, 0.68, 0.57], 5)
    k = portable.TURNS
    plans = np.stack([v - k, v + k], axis=2)
    plans /= np.maximum(1.0, np.max(abs(plans), axis=2, keepdims=True) / 0.95)
    return dict(
        base=np.zeros((7, 4, 5), np.float32),
        plans=plans.astype("<f4"),
        past=np.zeros((20, 2), np.float32),
    )


def test_posterior_matches_independent_augmented_parameter_solve():
    family = model()
    instruments = memory.Instrument.load(family)
    profiles = pad.configuration()[:, :20]
    rng = np.random.default_rng(785)
    measured = instruments.expected + rng.normal(0, 0.006, (4, 20))
    result = instruments.all_cases(measured)
    assert not result.modes[0].any() and not result.reduction[0].any()
    h = design.observation(family, profiles)
    for j, name in enumerate(design.NAMES):
        a = np.column_stack([h[j], np.full(20, design.ZERO_SD)]) / design.WHITE_SD
        c = np.linalg.inv(np.eye(25) + a.T @ a)
        b = (measured[j] - instruments.expected[j]) / design.WHITE_SD
        np.testing.assert_allclose(result.modes[j + 1], (c @ a.T @ b)[:-1], atol=1e-10)
        np.testing.assert_allclose(
            result.reduction[j + 1], np.eye(24) - c[:-1, :-1], atol=1e-10
        )
        only = instruments.condition(name, measured[j])
        np.testing.assert_array_equal(result.modes[j + 1], only.modes[0])
    with pytest.raises(ValueError):
        instruments.condition("unknown", measured[0])
    with pytest.raises(ValueError):
        instruments.condition("task", np.zeros(19))


def test_selected_memory_is_separable_and_blind_to_absent_inputs():
    family = model()
    instruments = memory.Instrument.load(family)
    x = sample()
    q = np.zeros((4, 20))
    q[2, 0] = 0.08
    field = memory.encode(family, instruments.all_cases(q), **x)
    blank = memory.encode(family, memory.Memory.empty(), **x)
    assert not blank[..., memory.COMMON :].any()
    np.testing.assert_array_equal(field[0], blank[0])
    for i, name in enumerate(design.NAMES):
        f = memory.encode(family, instruments.condition(name, q[i]), **x)
        np.testing.assert_allclose(field[i + 1], f[0], atol=1e-7)
    q[2, 0] = 0
    other = memory.encode(family, instruments.all_cases(q), **x)
    assert np.max(abs(field[3] - other[3])) > 0.001
    np.testing.assert_array_equal(field[[0, 1, 2, 4]], other[[0, 1, 2, 4]])
    with pytest.raises(TypeError):
        memory.encode(family, memory.Memory.empty(), **x, actual=x["base"])


def test_future_never_enters_past_response_taps():
    family = model()
    x = sample()
    initial, k = memory.basis(family, x["past"], x["plans"])
    v = sample()
    v["plans"][:, 15:] += 0.01
    other, q = memory.basis(family, v["past"], v["plans"])
    np.testing.assert_array_equal(initial[:, :3], other[:, :3])
    np.testing.assert_array_equal(k[:, :3], q[:, :3])
    assert not np.array_equal(q[:, 3], k[:, 3])


def test_replay_matches_torch_is_reflection_equivariant_and_has_no_future_input():
    torch.manual_seed(32)
    rng = np.random.default_rng(664)
    x = rng.uniform(-1, 1, size=(5, 7, 4, memory.CHANNELS)).astype("<f4")
    net = train.Update()
    blob = corpus.encode({k: v.numpy() for k, v in net.state_dict().items()})
    params = predict.read_arrays(blob)
    u = predict.member(x, params)
    v = net(torch.from_numpy(x)).detach().numpy()
    np.testing.assert_allclose(u, v, atol=2e-8, rtol=1e-6)
    np.testing.assert_allclose(
        predict.member(x * memory.SIGN, params), u * predict.OUTPUT, atol=1e-8
    )
    x[:, :, 3, :] = 7
    np.testing.assert_array_equal(predict.member(x, params)[:, :, :3], u[:, :, :3])
    with pytest.raises(ValueError):
        predict.read_arrays(corpus.encode({"a": np.zeros(1)}))
    with pytest.raises(ValueError):
        predict.adjust(x, np.zeros((*x.shape[:-1], 5), "f"), [params])


def test_substitution_never_crosses_shards_or_enters_training():
    keys = dataset.assignments(96, "test", "substitute")
    np.testing.assert_array_equal(keys // 32, np.arange(96) // 32)
    assert np.all(keys != np.arange(96))
    for bad in ("fit", "dev", "calibration", "lag_grip"):
        with pytest.raises(ValueError):
            dataset.assignments(32, bad, "substitute")
    with pytest.raises(ValueError):
        dataset.join(None, None, None, "test", "", pilot=True)


def test_frozen_study_has_no_truth_fields_in_the_motion_features():
    family = model()
    inputs = memory.Instrument.load(family)
    commands = sample()
    y = np.zeros((4, 20))
    assert memory.encode(family, inputs.all_cases(y), **commands).shape == (
        5,
        7,
        4,
        memory.CHANNELS,
    )
    with pytest.raises(ValueError):
        inputs.condition("turn", np.full(20, np.inf))


def test_matching_history_has_its_own_file_digest(tmp_path):
    from rover_replay.records import digest

    data = dict(
        past=np.zeros((2, 20, 2), dtype="<f4"),
        plans=np.zeros((2, 7, 20, 2), dtype="<f4"),
    )
    for start in (0, 32):
        file = corpus.artifact(tmp_path, "test", start)
        file.parent.mkdir(exist_ok=True)
        raw = corpus.encode(dict(**data, ignored=np.array([start])))
        file.write_bytes(raw)
        entry = dict(first=start, count=2, sha256=digest(b"different motors"))
        nominal = dict(entry, sha256=digest(raw))
        dataset.match_old(tmp_path, data, entry, nominal)
        with pytest.raises(ValueError, match="simulation data"):
            dataset.match_old(tmp_path, data, entry, entry)
        for k in ("past", "plans"):
            other = data.copy()
            other[k] = data[k].copy()
            other[k].flat[-1] = 0.25
            with pytest.raises(ValueError, match="unmatched"):
                dataset.match_old(tmp_path, other, entry, nominal)
        for k in ("first", "count"):
            with pytest.raises(ValueError, match="unpaired"):
                dataset.match_old(tmp_path, data, entry, {**nominal, k: 42})
        file.write_bytes(raw + b"x")
        with pytest.raises(ValueError, match="simulation data"):
            dataset.match_old(tmp_path, data, entry, nominal)
