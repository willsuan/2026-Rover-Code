"""Reject swapped identities and show which original vetoes survive review."""

import numpy as np
import pytest
from rover_replay.records import canonical, digest
from .. import assessment as a, screening
from ..augmentation.test_score import panel
from . import consequence as c, detector, features, histories, study


def test_block_resampling_stays_at_the_shard_level():
    yes = np.ones(32, bool)
    x = np.r_[yes, ~yes]
    r = study.ranges(x)
    assert r == dict(n=64, total=32.0, rate=0.5, lo=0.0, hi=1.0, draws=4000)
    assert study.ranges(x, x)["rate"] == 1.0
    with pytest.raises(ValueError):
        study.ranges(x[:-1])
    with pytest.raises(ValueError):
        study.ranges(x, ~np.ones_like(x))


def test_threshold_and_veto_channels(tmp_path):
    high = np.ones(128, bool)
    active = high.copy()
    active[:64] = False
    high[17] = False
    scores = {
        "peak": np.linspace(0, 10, 128),
        "contrastive": np.zeros(128),
        "gap": np.full(128, 0.25),
    }
    levels = {k: detector.threshold(np.full(3072, 0.25)) for k in scores}
    record = dict(levels=levels, method="gap", wheels=True)
    result, trace = study.summarize(high, active, scores, record)
    np.testing.assert_array_equal(trace["veto"], ~high)
    assert trace["strict"].sum() == 64 and result["unsupported"] == 1
    assert trace["peak.alarm"].sum() > 100
    metadata = dict(
        version="motion-cutoffs-1",
        selection="lock",
        levels=dict(full=record, yaw=dict(record, wheels=False)),
        source="calib",
    )
    info = dict(
        fit="fit", dev="dev", runs={k: dict(method="gap") for k in histories.SENSORS}
    )
    raw = canonical(metadata)
    path = tmp_path / "cal.json"
    path.write_bytes(raw)
    assert study.read(path, digest(raw), "lock", info) == metadata
    for key, expected in [("other", digest(raw)), ("lock", "c" * 64)]:
        with pytest.raises(ValueError):
            study.read(path, expected, key, info)
    with pytest.raises(ValueError):
        study.read(path, digest(raw), "lock", dict(info, dev="calib"))


def test_missing_wheel_disagreement_independent_of_wheel_trace():
    rng = np.random.default_rng(17)
    d = histories.Blocks(
        rng.random((32, 3, 315), dtype="f"),
        np.ones(32, bool),
        rng.normal(0, 0.02, (32, 3, 2)).astype("f"),
        "x",
        "dev",
        "clean",
    )
    model = {k: np.zeros(s) for k, s in detector.SHAPES.items()}
    model["scale"].fill(1)
    a0 = study.inspect_all(d, "yaw", "wrong_view", model)
    d.motion[:, :, 0] = 0.5
    a1 = study.inspect_all(d, "yaw", "wrong_view", model)
    for k in features.NAMES:
        np.testing.assert_array_equal(a0[-1][k], a1[-1][k])
    with pytest.raises(ValueError):
        study.inspect_all(d, "decide", "wrong_view", model)


def test_recompute_actions_then_apply_whole_start_veto():
    p, original = panel(128)
    models = {k: original["flow"] for k in c.PLANNERS}
    g = p.references()[1].probability
    cuts = screening.calibrate(models, g, p.support, p.actual, p.hit)
    _, trace, _ = screening.evaluate(models, g, p.support, p.actual, p.hit, cuts)
    rows = dict(link=p.raw["link"], support=p.support, physical=p.actual, contact=p.hit)
    flag = np.arange(len(p.data)) % 4 == 0
    gates = dict(veto=flag, strict=flag.copy())
    result = c.compare(rows, models, trace, cuts, gates)
    assert result["sadl"]["veto"]["delta"]["held"]["total"] == 32
    assert result["sadl"]["veto"]["delta"]["strike"]["total"] == 0
    assert result["sadl"]["before"]["primary"]["holds"] == 1
    assert not c.outcome(dict(test=result, wrong_view=result), "sadl")["passed"]
    trace["sadl.guarded1.endpoint"][1] = 1
    with pytest.raises(ValueError):
        c.compare(rows, models, trace, cuts, gates)


def test_reject_illegal_strict_mask_and_changed_start():
    p, models = panel(128)
    rank = models["flow"].ranks()["endpoint"]
    chosen = a.decide(rank, p.support).astype("i1")
    mask = np.zeros(len(p.data), bool)
    for invalid in (
        dict(veto=~mask, strict=mask),
        dict(veto=mask, strict=mask[:-1]),
        {},
    ):
        with pytest.raises(ValueError):
            c.apply_veto(rank, p.support, chosen, p.actual, p.hit, invalid)
    result = c.apply_veto(
        rank, p.support, chosen, p.actual, p.hit, dict(veto=~mask, strict=~mask)
    )
    assert result["veto"]["after"]["primary"]["holds"] == 128
    assert result["veto"]["after"]["primary"]["strikes"] == 0
    assert result["veto"]["after"]["primary"]["useful"] == 0


def test_practical_rule_is_inclusive_and_requires_an_existing_failure():
    def summary(before, after, delta):
        return {
            "sadl": {
                "before": {"primary": {"strikes": before}},
                "veto": {
                    "after": {"primary": {"strikes": after}},
                    "delta": {
                        "strike": {"total": after - before},
                        "useful": {"rate": delta},
                    },
                },
            }
        }

    results = dict(wrong_view=summary(8, 2, 0), test=summary(0, 0, -0.02))
    assert c.outcome(results, "sadl")["passed"]
    for name, value in (
        ("wrong_view", summary(0, 0, 0)),
        ("wrong_view", summary(8, 3, 0)),
        ("test", summary(0, 0, -0.021)),
        ("test", summary(0, 1, 0)),
    ):
        assert not c.outcome(dict(results, **{name: value}), "sadl")["passed"]
