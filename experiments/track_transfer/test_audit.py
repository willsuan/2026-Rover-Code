"""Independent frame reconstruction and the timing fixture use no recordings."""

import json
import math
from dataclasses import replace
import numpy as np
import pytest
from rover_replay.records import canonical, digest
from . import audit, mechanics, recordings, timing, train, predict, study, network
from .test_motion import data


def test_unaligned_angle_and_reserved_command_key():
    columns = recordings.COLUMNS
    rows = [columns]
    for i in range(22):
        rows.append(
            ",".join(
                str(z)
                for z in [
                    10**18 + i * 100_000_000,
                    1.0,
                    2.0 + i,
                    3.0,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.2,
                    0.1,
                    0.8,
                ]
            )
        )
    times, poses, actions = audit.table(("\n".join(rows) + "\n").encode())
    assert times[1] - times[0] == 100_000_000
    assert actions[-1] == (0.1, 0.8) and audit.blocked(actions[0])
    np.testing.assert_allclose(
        list(audit.relative(poses, 0))[-1], [20, 0, 0], atol=1e-12
    )
    assert poses[0][1] == pytest.approx(math.pi / 2)
    with pytest.raises(ValueError, match="schema"):
        audit.table(b"stamp_ns,wrong,header")


def test_numeric_forecasts_are_checked_against_reference(tmp_path):
    train.setup(train.SEEDS[0])
    p = data()
    arms = train.readers(train.anchors(p))
    readers = {
        k: [network.Predictor(design).eval() for _ in train.SEEDS]
        for k, design in network.DESIGNS.items()
    }
    models = predict.Roster(*arms, readers, {})
    item, arrays = study.evaluate(models, replace(p, split="dev"), "observed")
    key = study.save_run(tmp_path, "source", item, arrays, False)
    path = tmp_path / "source.json"
    records = list(
        zip(
            p.route,
            p.row,
            p.masks()["transition"],
            p.masks()["reserve"],
            p.trajectory.copy(),
            strict=True,
        )
    )
    assert audit.check(path, key, records)["predictions"] == len(p) * 14
    records[0][4][3, 0] += 0.5
    with pytest.raises(ValueError, match="displacement"):
        audit.check(path, key, records)
    record = json.loads(path.read_bytes())
    record["n"] -= 1
    changed = canonical(record)
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="unrecognized"):
        audit.check(path, key, records)
    with pytest.raises(ValueError, match="coordinates"):
        audit.check(path, digest(changed), records)


def test_shared_start_for_menu_and_reversed_measurement_order():
    q = data().request
    menu = timing.menu(q, 0, 7)
    np.testing.assert_array_equal(menu.history, np.repeat(q.history[:1], 7, axis=0))
    assert not np.array_equal(menu.control[0], menu.control[1])
    readers = {
        "one": lambda x: mechanics.integrate(mechanics.immediate(x)),
        "two": lambda x: mechanics.integrate(mechanics.constant(x)),
    }
    a, s = timing.bench(readers, q, repeat=3, sizes=(7,))
    b, u = timing.bench(readers, q, True, repeat=3, sizes=(7,))
    assert s == u and a["7"]["two"]["n"] == b["7"]["one"]["n"] == 3
    with pytest.raises(ValueError, match="menu"):
        timing.menu(q, 4, 0)
