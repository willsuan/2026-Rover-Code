from dataclasses import asdict, replace
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")
from rover_replay.records import canonical, digest
from trajectory_study import trials
from . import choice, experiment, panel, score, models
from .test_experiment import Fake


@pytest.mark.parametrize("declined", [False, True])
def test_rescore_from_mechanical_arrays(declined):
    c = trials.course(161309, "combined", 2)
    if declined:
        c = replace(c, outages=np.ones_like(c.outages))
    cfg = choice.Settings(reward=9.0, reserve=0.05, levels=2)
    r = experiment.attempt(c, "detour" if declined else "original", Fake(), cfg=cfg)
    record = dict(summary=r.summary())
    raw = panel.capture(r)
    verified = score.recompute(record, raw, c.route, cfg)
    assert verified["success"] == r.summary()["no_contact_success"]
    assert verified["declined"] == declined
    for change in ("route", "coast", "decision", "force", "tilt", "latch", "estimated"):
        info = deepcopy(record)
        data = {k: v.copy() for k, v in raw.items()}
        if change == "route":
            data["intended"][33, 1] += 0.01
        if change == "coast":
            data["commands"][-1] = 0.1
        if change == "decision":
            info["summary"]["no_contact_success"] = not verified["success"]
        if change == "force":
            data["peak"][34, 10] = 0 if data["belly"][35] else 2.0
        if change == "tilt":
            data["tilt"][0] = 0.91
        if change == "latch":
            info["summary"]["first_hold"] = 41
        if change == "estimated":
            info["summary"]["tracking_m"] += 0.10
        with pytest.raises(ValueError):
            score.recompute(info, data, c.route, cfg)


def test_panel_manifest_round_trip_and_corruption(tmp_path, monkeypatch):
    bank = models.Suite(
        {"rolling": Fake(), "previous": Fake()},
        {"fused": None, "tuned": None, "learned": None},
        {
            k: "2" * 64
            for k in (
                "prior",
                "wheels",
                "rolling",
                "rolling_height",
                "contour",
                "geometry",
            )
        },
        choice.Settings(),
    )
    record = panel.spec("test", 1, 1, 9571, bank.identities, bank.settings)
    # Repeat a known result here to exercise journal handling separately
    # from the trained weight files and the nine-arm comparison itself.
    trial = experiment.attempt(trials.course(9571, "test", 0), "original", Fake())
    monkeypatch.setattr(models.Suite, "trial", lambda *args, **k: trial)
    signature = panel.write(tmp_path, record, bank)
    assert panel.write(tmp_path, record, bank) == signature
    assert panel.write(tmp_path, record, bank, verify=True) == signature
    spec, blocks, received = panel.inventory(tmp_path, "test")
    assert received == signature and spec["settings"] == asdict(bank.settings)
    raw = panel.load(tmp_path / "test", blocks[0])
    raw["poses"][0, 2, 0, 0] += 0.01
    with pytest.raises(ValueError):
        panel.check(raw, 1)
    path = tmp_path / "test" / blocks[0]["name"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        panel.load(tmp_path / "test", blocks[0])
    with pytest.raises(ValueError):
        panel.write(tmp_path, record, bank, verify=True)


def test_geometric_rule_bound_to_selection_manifest(tmp_path):
    path = tmp_path / "selection.json"
    data = dict(
        format="geometric-survey-1",
        scope="synthetic",
        dev="a" * 64,
        transform=digest(models.Path(models.analytic.__file__).read_bytes()),
        rule=dict(method="median", grow="holes", minimum=4, mm=82),
    )
    path.write_bytes(canonical(data) + b"\n")
    rule, key = models.rule(path, "a" * 64)
    assert rule == data["rule"] and len(key) == 64
    with pytest.raises(ValueError):
        models.rule(path, "b" * 64)
    data["rule"]["mm"] = 1
    path.write_bytes(canonical(data) + b"\n")
    with pytest.raises(ValueError):
        models.rule(path, "a" * 64)
