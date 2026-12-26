"""The repeated clock changes its order but must preserve every result."""

from dataclasses import replace

import numpy as np
import pytest
from rover_replay.records import canonical, digest

from .. import example
from . import decision, inputs, timing
from .test_decision import specimen


def suite():
    return {
        f"{kind}.{name}": [20, 51]
        for kind, names in timing.KINDS.items()
        for name in names
    }


def test_whole_path_and_tail_gates_not_head():
    values = suite()
    values["head.student"] = [1, 2]
    assert not timing.summary(values, 2)["pass_timing"]
    values["whole.student"] = [1, 52]
    check = timing.summary(values, 2)
    assert check["criteria"]["median_10_pct"] and not check["criteria"]["lower_p95"]
    values["whole.student"] = [10, 29]
    assert timing.summary(values, 2)["pass_timing"]
    values["head.student"] = [1, True]
    with pytest.raises(ValueError):
        timing.summary(values, 2)
    with pytest.raises(ValueError):
        timing.summary({}, 2)


def test_small_reversal_exercises_assembly():
    pytest.importorskip("_stereo_preview")
    pytest.importorskip("_future_inputs")
    samples = [example.load(0), example.load(15)]
    from .. import portable

    student = inputs.load()

    # Use the two bundled inputs to replay all clock positions with the same
    # small fit. The full comparison requires individually pinned weights.
    class Members:
        wheels = True

        def __init__(self, name):
            self.name = name

        def forward(self, v):
            return student.members[0].forward(v)

    trials = {}
    for tag in timing.NAMES:
        name = "student" if tag == "unfused" else tag
        if name == "paired":
            engine = decision.Baseline(student.reader)
        elif tag == "unfused":
            engine = portable.Replay.load(native=True)
        elif name == "ensemble":
            engine = replace(
                student, members=tuple(Members(k) for k in ("sadl", "second", "third"))
            )
        elif name == "no_wheels":

            class Blind(Members):
                wheels = False

            engine = replace(student, members=(Blind(name),))
        else:
            engine = replace(student, members=(Members(name),))
        trials[tag] = decision.Trial(engine, specimen(name))
    a, x = timing.sequence(trials, iter(samples), False, indices=(0, 1), warm=1)
    b, y = timing.sequence(trials, iter(samples), True, indices=(0, 1), warm=1)
    assert a == b and x != y
    assert all(len(row) == 2 for row in a.values())
    with pytest.raises(ValueError):
        timing.sequence(trials, iter(samples), False, indices=(1, 1), warm=1)


def test_clock_reconciliation_and_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "SESSIONS", (0, 4))
    values = suite()
    rec = dict(
        version="single-futures-1",
        backend={},
        ids=[0, 4],
        receipts={name: ["b" * 64, "c" * 64] for name in values},
    )
    p = tmp_path / "register"
    p.write_bytes(canonical(rec))

    def make(reverse):
        return dict(
            format="single-futures-time-1",
            records=digest(p.read_bytes()),
            reverse=reverse,
            init_ns={name: 5 for name in timing.NAMES},
            durations_ns=values,
            report=timing.summary(values, 2),
        )

    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(canonical(make(False)))
    b.write_bytes(canonical(make(True)))
    assert not timing.consolidate(p, a, b)["prefer_acceleration"]
    with pytest.raises(ValueError, match="mismatched"):
        timing.consolidate(p, b, a)
    forged = make(True)
    forged["report"]["pass_timing"] = True
    b.write_bytes(canonical(forged))
    with pytest.raises(ValueError, match="changed"):
        timing.consolidate(p, a, b)
    rec["receipts"]["whole.student"][1] = "f" * 64
    p.write_bytes(canonical(rec))
    with pytest.raises(ValueError, match="reconciled"):
        timing.consolidate(p, a, b)


def test_fingerprint_binds_output_dtype_and_axes():
    a = np.arange(6).astype("f")
    assert (
        len(
            {
                timing.fingerprint(t)
                for t in (a, a.astype(float), a.reshape(3, 2), a[::-1])
            }
        )
        == 4
    )
    with pytest.raises(ValueError):
        timing.fingerprint(a * np.nan)
