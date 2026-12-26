"""Feedback can only influence a later issue, even under clock ties and faults."""

from dataclasses import replace
import numpy as np
import pytest
from .. import recordings as rec
from . import radius, monitor, tape, replay, verify, study

NS = rec.NS


def synthetic(n=64):
    tick = np.arange(n) * (NS // 2)
    x = np.ones((n, 11), float)
    x[:, 2:] = 0
    x[:, 1] = np.arange(n) / n
    return tape.Tape(
        tick,
        tick + 2 * NS,
        np.zeros(n, np.int64),
        tick % NS == 0,
        x,
        0.1,
        np.linspace(0.1, 0.15, n),
        np.linspace(0.06, 0.4, n),
    )


def test_strict_capture_tie_uses_real_clock():
    r = synthetic()
    q = np.full(len(r.start), 0.1)
    a = replay.issue(r, q, "normal")
    assert a.count[:7].tolist() == [0, 0, 0, 0, 0, 0, 1]
    earlier = r.end.copy()
    earlier[0] -= 1
    b = replay.issue(replace(r, end=earlier), q, "normal")
    assert b.count[5] == 1


def test_unobserved_endpoint_cannot_change_an_earlier_issue():
    a = synthetic()
    flip = a.error.copy()
    flip[13:] += 3
    b = replace(a, error=flip)
    old, new = [replay.issue(t, t.scaled, "normal") for t in (a, b)]
    for k, v in old.predictions.items():
        np.testing.assert_array_equal(v[:19], new.predictions[k][:19])
    assert np.any(old.predictions["adaptive"][19:] != new.predictions["adaptive"][19:])


def test_file_boundary_is_a_hard_reset():
    source = synthetic()
    index = np.arange(len(source.start)) >= 32
    seq = replace(source, route=index.astype(np.int64))
    trace = replay.issue(seq, seq.scaled, "normal")
    assert trace.count[31] > 0 and trace.count[32] == 0
    assert trace.predictions["tracking"][32] == 0.1
    np.testing.assert_array_equal(
        trace.predictions["adaptive"][32:38], seq.scaled[32:38]
    )


@pytest.mark.parametrize("treatment", replay.REPORTS)
def test_explicit_replay_with_delays_and_missing_labels(treatment):
    r = synthetic(96)
    prior = 0.7 * r.scaled
    trace = replay.issue(r, prior, treatment)
    assert verify.audit(r, prior, treatment, trace) == 96 * 7
    if treatment == "missing":
        assert not trace.count.any()
        assert replay.results(r, trace)["methods"]["adaptive"]["late"] is None
        np.testing.assert_array_equal(trace.predictions["adaptive"], prior)
    trace.predictions["adaptive"][54] += 0.003
    with pytest.raises(ValueError, match="inconsistent"):
        verify.audit(r, prior, treatment, trace)


def test_original_threshold_gets_the_miss():
    m = monitor.Monitor(0.10, NS // 2)
    m.issue(0, 0.1, 0.1)
    m.issue(NS, 0.1, 0.1)
    m.receive(3 * NS, 0, 2 * NS, 0.11, valid=True)
    assert m.tracking == pytest.approx(0.145)
    m.receive(4 * NS, NS, 3 * NS, 0.11, valid=True)
    assert m.tracking == pytest.approx(0.190)
    assert m.labels == 2


def test_invalid_label_is_discarded_once():
    m = monitor.Monitor(0.15, 0)
    m.issue(1, 0.2, 0.1)
    m.receive(3 * NS, 1, 2 * NS, None, valid=False)
    assert m.invalid == 1 and m.labels == 0
    with pytest.raises(ValueError):
        m.receive(3 * NS, 1, 2 * NS, 0.5, valid=True)
    assert m.issue(4 * NS, 0.2, 0.1).adaptive == 0.1


def test_arrivals_may_reverse_but_clocks_cannot():
    m = monitor.Monitor(0.2, 0)
    m.issue(0, 0.2, 0.1)
    m.issue(NS, 0.2, 0.1)
    m.receive(3 * NS, NS, 3 * NS, 0.01, valid=True)
    m.receive(3 * NS, 0, 2 * NS, 0.03, valid=True)
    for t in (3 * NS, 2 * NS, -1, False):
        with pytest.raises(ValueError):
            m.issue(t, 0.2, 0.1)
    assert m.issue(4 * NS, 0.2, 0.1).feedback == 2


@pytest.mark.parametrize(
    "now,start,measurement,distance,valid",
    [
        (2 * NS, 0, 2 * NS, 0.10, True),
        (3 * NS, 0, 2 * NS + 50_000_001, 0.1, True),
        (3 * NS, 1, 2 * NS, 0.2, True),
        (4 * NS, 0, 2 * NS, np.nan, True),
        (4 * NS, 0, 2 * NS, -0.1, True),
        (4 * NS, 0, 2 * NS, 0.1, 1),
        (11 * NS, 0, 2 * NS, 0.1, True),
    ],
)
def test_rejected_reports_do_not_mutate_the_book(
    now, start, measurement, distance, valid
):
    m = monitor.Monitor(0.2, NS // 2)
    m.issue(0, 0.2, 0.1)
    with pytest.raises(ValueError):
        m.receive(now, start, measurement, distance, valid=valid)
    assert m.labels == 0 and m.last == 0 and len(m.pending) == 1


def test_no_unbounded_outstanding_history():
    m = monitor.Monitor(0.2, 0)
    for i in range(1000):
        m.issue(i * NS // 2, 0.1, 0.1)
    assert len(m.pending) == 21
    assert m.expired == 979


def test_conditional_is_causal_and_reflection_invariant():
    rng = np.random.default_rng(1491)
    r = rec.Request(
        0.1 * rng.normal(size=(8, 10, 8)), 0.2 * rng.normal(size=(8, 20, 2))
    )
    sigma = np.full(8, 0.01)
    err = np.full(8, 0.03)
    a = radius.features(r, sigma, err)
    b = radius.features(r.reflect(), sigma, err)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        radius.features(r.prefix(4), sigma, err)


def test_nonnegative_quantile_and_whole_file_exclusion():
    a = synthetic(140)
    ii = np.arange(140) % 35
    x = a.x.copy()
    x[:, 1] = ii / 35
    b = replace(a, x=x, error=0.07 + 0.1 * x[:, 1], route=np.arange(140) // 35)
    pred = study.out_of_file(b)
    y = b.error.copy()
    y[:35] *= 0.4
    c = study.out_of_file(replace(b, error=y))
    np.testing.assert_array_equal(pred[:35], c[:35])
    assert np.all(np.diff(pred[:35]) > 0)
    assert np.all(pred >= 0.02)


def test_objective_charges_excessive_width():
    actual = np.full(3, 0.1)
    np.testing.assert_allclose(
        replay.loss(np.array([0.2, 0.1, 0]), actual), [0.01, 0.0, 0.09]
    )
    assert replay.stats(np.arange(3), actual, actual)["coverage"] == 1.0


def test_progress_requires_both_sites_and_strict_loss_gains():
    cells = {
        k: {"all": {"coverage": 0.91, "loss_m": v}}
        for k, v in {"adaptive": 0.01, "rolling": 0.02, "scaled": 0.015}.items()
    }
    reports = {
        s: {"observed": {"normal": {"methods": cells}}} for s in ("grass", "gravel")
    }
    assert replay.decision(reports)["prefer_in_next_trial"]
    cells["adaptive"]["all"]["loss_m"] = 0.015
    assert not replay.decision(reports)["prefer_in_next_trial"]
    cells["adaptive"]["all"].update(coverage=0.96, loss_m=0.0)
    assert not replay.decision(reports)["prefer_in_next_trial"]
