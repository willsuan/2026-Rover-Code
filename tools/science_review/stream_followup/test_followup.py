"""Direction, leakage, coverage and browser parity checks."""

from dataclasses import replace
from datetime import date
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from . import models as m
from . import study as s

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def records():
    root = os.getenv("ROVER_STREAM_SOURCES")
    if not root:
        pytest.skip("Set ROVER_STREAM_SOURCES to the six public HF459 v1 CSVs")
    return s.original.read(Path(root))


@pytest.fixture(scope="module")
def trials(records):
    return [s.evaluate(records, mode) for mode in s.SPLITS]


def fixture():
    rng = np.random.default_rng(224)
    x = rng.uniform(0.1, 3, (12, 451))
    x[:, -1] = -0.1
    y = rng.uniform(1, 20, 12)
    z = rng.uniform(0.1, 3, (5, 451))
    z[0, m.A] = x[:, m.A].min() / 2
    z[1, m.A] = x[:, m.A].max() * 2
    return x, y, z


def test_nonnegative_line_on_constant_and_both_constraint_edges():
    x = np.arange(1.0, 5.0)
    z = np.array([0.0, 2.0, 7.0])
    np.testing.assert_allclose(m.positive_line(x, 3 * x + 2, z), 3 * z + 2)
    np.testing.assert_allclose(m.positive_line(x, 5 - x, z), 2.5)
    np.testing.assert_allclose(m.positive_line(np.ones_like(x), x, z), 2.5)
    y = 3 * x - 2
    np.testing.assert_allclose(m.positive_line(x, y, z), z * (x @ y) / (x @ x))


def test_shape_constant_ratio_and_scale_equivariance():
    x, y, z = fixture()
    for bands in ((m.C,), (m.B, m.C, m.D)):
        np.testing.assert_allclose(m.shape(x, 4 * x[:, m.A], z, bands), 4 * z[:, m.A])
        np.testing.assert_allclose(m.shape(x, y, 2 * z, bands), 2 * m.shape(x, y, z, bands))
    # At identical ratios, one high log residual contributes only 0.1.
    x = np.ones_like(x)
    y = np.ones(len(x))
    y[-1] = 1000.0
    np.testing.assert_allclose(m.shape(x, y, x), np.exp(0.1 / (len(y) - 1)))


def test_zero_intercept_matches_rank_one_and_two_models():
    rng = np.random.default_rng(5)
    x = rng.uniform(1.0, 3.0, (8, 2))
    q = rng.uniform(1.0, 3.0, (4, 2))
    targets = 2 * x[:, 0] + 3 * x[:, 1]
    np.testing.assert_allclose(m.zero_intercept(x, targets, q), 2 * q[:, 0] + 3 * q[:, 1])
    one = np.repeat(x[:, :1], 7, axis=1)
    np.testing.assert_allclose(m.zero_intercept(one, 2 * one[:, 0], one), 2 * one[:, 0])
    np.testing.assert_array_equal(m.zero_intercept(x, targets, np.zeros_like(q)), np.zeros(len(q)))
    np.testing.assert_array_equal(m.zero_intercept(x, targets * 0, q), np.zeros(len(q)))
    # Passing through zero imposes no sign constraint on a new spectral shape.
    y = 4 * x[:, 0] - x[:, 1]
    pred = m.zero_intercept(x, y, np.array([[1.0, 10.0]]))
    assert pred[0] == pytest.approx(-6.0)


def test_taper_interpolates_origin_to_training_boundary():
    x, y, z = fixture()
    a = x[:, m.A]
    low = z[0, m.A] / a.min()
    expected = s.response_path(x, y, z[:1] / low, 2)[0][0, -1] * low
    fits = m.predict(x, y, z)
    assert fits["post_taper"][0] == pytest.approx(expected)
    assert fits["post_taper"][1] == fits["pls"][1]
    assert fits["post_switch"][0] == fits["origin"][0]
    assert fits["post_switch"][1] == fits["pls"][1]
    ratios = y / a
    bounded = fits["post_bounds"] / z[:, m.A]
    assert np.all((bounded >= ratios.min() - 1e-12) & (bounded <= ratios.max() + 1e-12))
    edges = np.array([x[np.argmin(a)], x[np.argmax(a)]])
    assert not np.any(m.outside(x, edges))


def test_signed_coefficients_are_retained_without_mutation_or_batch_effects():
    x, y, z = fixture()
    backup = [a.copy() for a in (x, y, z)]
    together = m.predict(x, y, z)
    assert tuple(together) == m.ALL
    for j, r in enumerate(z):
        alone = m.predict(x, y, r[None, :])
        for method in m.ALL:
            assert alone[method][0] == pytest.approx(together[method][j], abs=1e-10)
    for original, current in zip(backup, (x, y, z)):
        np.testing.assert_array_equal(current, original)


def test_reject_malformed_arrays_or_invalid_log_inputs():
    x, y, z = fixture()
    for bad in [(x[:2], y[:2], z), (x, y[:-1], z), (x, y, z[:0]), (x[:, :-1], y, z[:, :-1])]:
        with pytest.raises(ValueError, match="aligned"):
            m.predict(*bad)
    for value in [0.0, -1.0, np.nan, np.inf]:
        bad = z.copy()
        bad[:, m.C] = value
        with pytest.raises(ValueError):
            m.predict(x, y, bad)
        targets = y.copy()
        targets[0] = value
        with pytest.raises(ValueError):
            m.predict(x, targets, z)


def test_early_holdout_obeys_both_group_and_date():
    dates = np.array([date(yr, 1, 1) for yr in [2023, 2024, 2025]])
    s0 = s.original.Readings(
        np.repeat(["al", "au", "nb"], 3), np.tile(dates, 3), np.ones(9), np.ones((9, 451))
    )
    rows = list(s.folds(s0, "new_brook_2024"))
    assert [(a.sum(), b.sum()) for a, b in rows] == [(1, 2), (2, 1)]
    for fit, held in rows:
        assert set(s0.brooks[fit]).isdisjoint(s0.brooks[held])
        assert set(s0.dates[fit]) == {dates[0]}
        assert set(s0.dates[held]) == {dates[1]}
    with pytest.raises(ValueError, match="split"):
        list(s.folds(s0, "invalid"))


def test_no_leakage_from_future_labels_or_excluded_rows(records):
    for mode in ("new_brook_2025", "new_brook_2024"):
        trial = s.evaluate(records, mode)
        for f, t in s.folds(records, mode):
            x = records.coefficients.copy()
            y = records.doc.copy()
            y[~f] += 1e4
            x[~(f | t)] *= 100
            perturbed = s.evaluate(replace(records, coefficients=x, doc=y), mode)
            held = trial.samples.brooks == records.brooks[t][0]
            for k in m.ALL:
                np.testing.assert_allclose(perturbed.estimates[k][held], trial.estimates[k][held])


def test_summary_scores_and_complete_coverage(trials):
    report = s.summary(trials)
    assert report == json.loads(s.SUMMARY.read_text(encoding="utf8"))
    csv = s.render_csv((r for trial in trials for r in trial.results()), 6)
    assert csv == s.REPORT.read_text(encoding="utf8")
    previous = json.loads(s.original.REFERENCE.read_text(encoding="utf8"))
    for mode in s.original.MODES:
        for group in s.MAIN:
            want = previous["splits"][mode]["results"][group]["models"]["pls2"]
            got = report["splits"][mode]["results"][group]["models"]["pls2"]
            assert got == want
    for trial, expected in zip(trials, (24, 24, 96, 36)):
        assert len({(r["date"], r["station"]) for r in trial.predictions()}) == expected
        assert len(trial.samples.doc) == expected
        assert all(np.isfinite(v).all() for v in trial.estimates.values())
    p = trials[0]
    assert p.low.sum() == 14 and p.high.sum() == 8 and not np.any(p.low & p.high)
    assert (p.estimates["pls"] < 0).sum() == 3
    assert set(p.samples.station[p.estimates["pls"] < 0]) == {"au"}
    assert (p.estimates["post_zero"] > 0).all()
    assert p.scores(np.ones(24, dtype=bool), "floor")["floored"] == 3
    failures, (_, high) = p.comparison()
    assert "All RMSE" in failures and high < 0


def test_switch_is_discontinuous_on_numerical_probe(records):
    jumps = s.boundary_jumps(records)
    assert jumps["post_switch"] > 2.0
    for k in ("pls", "post_zero", "post_taper", "post_bounds"):
        assert jumps[k] < 0.0001


def test_browser_zero_intercept_matches_all_independent_predictions(records, trials):
    code = """
    const {replay,replayZero,modes}=require("../stream_fit.js");
    const assert=require("node:assert/strict");
    const data=require("node:fs").readFileSync(0,"utf8");
    const rows=JSON.parse(data);
    assert.throws(()=>replayZero(rows,modes[0],420));
    assert.throws(()=>replayZero(rows,"unknown"));
    assert.throws(()=>replayZero([{values:[]}],modes[0]));
    const results={};
    for(const mode of modes){
        const a=replay(rows,mode,250), b=replayZero(rows,mode);
        assert.deepEqual(b,replayZero(rows,mode,250));
        assert.deepEqual(a,replay(rows,mode,250));
        assert.equal(a.length,b.length);
        results[mode]=b.map(({key,row,n,brook,estimate},i)=>{
            assert.equal(a[i].row,row);
            assert.equal(a[i].key,key);
            assert.equal(a[i].brook,brook);
            assert.equal(a[i].n,n);
            return [key,estimate];
        });
    }
    assert.equal(JSON.stringify(rows),JSON.stringify(JSON.parse(data)));
    process.stdout.write(JSON.stringify(results));
    """
    raw = s.original.export(records, s.summary(trials))["rows"]
    values = json.loads(
        subprocess.check_output(["node", "-e", code], cwd=HERE, input=json.dumps(raw), text=True)
    )
    count = 0
    worst = 0.0
    for trial in trials[:3]:
        forecasts = {
            r["station"] + "-" + r["date"].isoformat(): r["post_zero"] for r in trial.predictions()
        }
        rows = values[trial.mode]
        assert len(forecasts) == len(rows)
        assert set(forecasts) == {key for key, _ in rows}
        for key, v in rows:
            worst = max(worst, abs(forecasts[key] - v))
            count += 1
    print(f"{count} cross-language zero-intercept estimates, maximum difference {worst}")
    assert count == 144 and worst < 1e-9
