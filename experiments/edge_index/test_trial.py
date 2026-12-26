from copy import deepcopy

import numpy as np
import pytest
from edge_witness.test_trial import synthetic_pair
from rover_replay.records import canonical, digest

from . import ambiguity as B, trial as R, demo, bench, reader, score


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    _, central, earlier, _, inputs = synthetic_pair(tmp_path_factory)
    bank = reader.prepare()
    current, archive = R.evaluate("matched", central, earlier, inputs, bank, True)
    R.vector(central, earlier, current, bank)
    return central, earlier, current, bank, archive


def test_all_unchanged_measurements_and_control_decisions_match(paired):
    _, previous, current, bank, _ = paired
    for key in R.A.CASES:
        submitted = current["observations"][key]
        entry = previous["observations"][key][str(bank.plan.width)]
        assert submitted["packet"] == entry["packet"]
        assert submitted["extra"] is None
        for label in ("grouped", "strict"):
            assert submitted["withdraw"][label] == entry["withdraw"][label]


def test_displaced_samples_use_the_exact_same_noise_at_each_angular_location(paired):
    _, _, _, bank, archive = paired
    plan = bank.plan
    for key, (source, actual) in R.EXTRA.items():
        measured = R.sample(archive, plan, key)
        columns, ids = B.address(plan.pixels, plan.width, actual)
        positions = np.searchsorted(archive.pixels, ids)
        comparison = archive.depths[R.A.CASES[source].stream][:, positions]
        assert np.array_equal(measured[:, columns], comparison, equal_nan=True)
        absent = np.setdiff1d(np.arange(len(plan.pixels)), columns)
        assert np.isnan(measured[:, absent]).all()


@pytest.mark.parametrize("fault", ["packet", "decision", "condition"])
def test_altered_reference_and_fault_decisions_are_rejected(paired, fault):
    previous, source, current, bank, _ = paired
    altered = deepcopy(current)
    data = altered["observations"]
    if fault == "packet":
        data["moved"]["packet"] = "a" * 64
    if fault == "decision":
        vote = data["mixed_common"]["withdraw"]
        vote["bounded"] = not vote["bounded"]
    if fault == "condition":
        del data["double_moved"]
    altered["seal"] = digest(canonical(data))
    with pytest.raises(ValueError):
        R.vector(previous, source, altered, bank)


def test_packet_reader_and_latency_paths_match(paired, tmp_path):
    previous, _, current, bank, archive = paired
    key = "mixed_moved"
    example = demo.export(tmp_path, key, previous, current, bank, archive, False)
    assert reader.review(tmp_path / key, bank) == example["decision"]
    results = bench.compare(tmp_path / key, bank, example, 1)
    assert set(results) == {"fixed", "bounded", "read_fixed", "read_bounded"}
    assert all(v["n"] == 1 for v in results.values())


def test_new_coverage_can_admit_wrong_registrations():
    before = {k: np.zeros(2, bool) for k in ("accepted", "inaccurate", "true", "false")}
    after = {k: np.array([True, False]) for k in before}
    after["true"] = before["true"]
    record = score.difference(after, before, effects=False)
    assert record["newly_inaccurate"] == record["added_false"] == 1
    assert record["newly_accurate"] == record["recovered_true"] == 0
