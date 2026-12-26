import numpy as np
import pytest

from ..missing_rates import response
from . import design, pad, record


def test_all_candidates_match_schedule_cost_and_initial_rest():
    all_profiles = design.menus()
    assert all_profiles.shape == (50176, 8, 2)
    assert len(set(map(tuple, all_profiles.reshape(-1, 16)))) == len(all_profiles)
    u = design.demands(all_profiles)
    assert np.max(abs(u)) == 0.18 and not u[:, 16:].any()
    np.testing.assert_allclose(u.sum(1), 0, atol=1e-14)
    np.testing.assert_allclose((u * u).sum(1), 12 * 0.18**2)
    assert abs(u.cumsum(1)).max() <= 0.36 + 1e-12
    assert np.array_equal(design.frozen()[0], u[[13050, 13157, 5680, 4871]])
    with pytest.raises(ValueError):
        design.demands(all_profiles * 2)


def test_design_criterion_matches_mode_space_inverse():
    rng = np.random.default_rng(1024)
    family = response.Family(np.zeros((18, 7)), rng.normal(size=(18, 7, 24)) * 0.015)
    controls = pad.configuration()[:, :20]
    H = design.observation(family, controls)
    G = design.task_basis(family)
    info, ratio = design.criteria(family, controls)
    for j, k in enumerate(H):
        precision = np.eye(24) + k.T @ np.linalg.solve(design.NOISE, k)
        posterior = np.linalg.inv(precision)
        np.testing.assert_allclose(
            info[j], 0.5 * np.linalg.slogdet(precision)[1], rtol=1e-11
        )
        np.testing.assert_allclose(
            ratio[j], np.trace(G @ posterior @ G.T) / np.square(G).sum(), rtol=1e-11
        )


def test_matched_edge_conditions_share_perturbations():
    x = np.zeros((4, 20))
    a = pad.disturb(x, "test", 42)
    np.testing.assert_array_equal(a, pad.disturb(x, "geometry", 42))
    np.testing.assert_array_equal(a, pad.disturb(x, "lag_grip", 42))
    assert not np.array_equal(a, pad.disturb(x, "dev", 42))
    assert not np.array_equal(a, pad.disturb(x, "test", 43))
    assert np.unique(a, axis=0).shape == (1, 20)


def test_no_partial_held_output(tmp_path):
    with pytest.raises(ValueError):
        record.create(tmp_path, "geometry", tmp_path, limit=16)
    with pytest.raises(ValueError):
        record.load(tmp_path, "calibration", "", "", pilot=True)
    with pytest.raises(ValueError):
        record.create(tmp_path, "dev", tmp_path, workers=0)


def test_folded_orientation_is_not_a_heading():
    x = np.zeros((4, 151, 45))
    x[:, :, 3] = 2**-0.5
    x[:, :, 5] = 2**-0.5
    with pytest.raises(ValueError):
        pad.angles(x)


def test_pad_yaw_inputs_ignore_unreported_after_motion():
    q = np.zeros((4, 151, 45))
    q[:, :, 3] = 1.0
    q[:, :, 22] = np.arange(151)[None] * 0.0001
    f = np.zeros((4, 150, 11))
    fitted, metrics = pad.summarize(q, f)
    q[:, 101:, 22] = 1.5
    after, changed = pad.summarize(q, f)
    np.testing.assert_array_equal(fitted, after)
    np.testing.assert_array_equal(fitted, q[:, 5:101:5, 22])
    assert not np.array_equal(metrics, changed)
    f[2, 110, 4] = 37
    np.testing.assert_array_equal(pad.summarize(q, f)[0], fitted)
    assert pad.summarize(q, f)[1][2, pad.COLUMNS.index("contact_peak_n")] == 37.0


def test_numeric_reader_denies_changed_record(tmp_path):
    from .. import corpus
    from rover_replay.records import digest

    src = tmp_path / "gyro.npz"
    blob = corpus.encode({"gyro": np.zeros((4, 20), dtype="<f4")})
    src.write_bytes(blob)
    assert not record.read(src, digest(blob), {"gyro": ((4, 20), "<f4")})[
        "gyro"
    ].flags.writeable
    with pytest.raises(ValueError):
        record.read(src, digest(blob), {"gyro": ((1, 4, 20), "<f4")})
    with pytest.raises(ValueError):
        record.read(src, "changed", {"gyro": ((4, 20), "<f4")})


def test_slow_reader_and_substep_solver_are_equal():
    pytest.importorskip("_rate_sampler")
    pytest.importorskip("_contact_sampling")
    from .check import verify

    clear, strike = verify()
    assert clear[0] == 4 and strike[0] == 7
    assert strike[2] > 1
    assert max(clear[1], strike[1]) < 1e-12


def test_native_width_and_nan_guarded():
    core = pytest.importorskip("_rate_sampler")
    from rover_dynamics.run import Rig

    rig = Rig()
    initial = pad.initial(rig)
    u = np.zeros((1, 1, 6))
    for value in (np.nan, np.inf, 21.0):
        u[0, 0, 5] = value
        with pytest.raises(ValueError):
            core.record(rig.model, initial, u)
    with pytest.raises(ValueError):
        core.record(rig.model, initial, np.zeros((1, 1, 5)))
    with pytest.raises(TypeError):
        core.record(rig.model, initial, np.zeros((1, 1, 6), dtype="<f4"))
    with pytest.raises(ValueError):
        core.record(rig.model, initial[:-1], np.zeros((1, 1, 6)))
