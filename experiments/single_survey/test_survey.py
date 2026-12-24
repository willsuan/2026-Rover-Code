"""Selection, chronology, pairing and candidate checks without model training."""

from types import SimpleNamespace
import numpy as np
import pytest
from hazard_map import blocks, predict, metrics, features
from rover_replay.records import digest, canonical

from . import drive, driving_score, evaluate, model, project


def checkpoint(folder, arm="measured"):
    kind = project.KINDS[arm]
    rng = np.random.default_rng(4)
    params = {
        k: rng.normal(0, 0.08, shape).astype("f4")
        for k, shape in predict.layout(kind).items()
    }
    blob = blocks.encode(params)
    (folder / "weights.npz").write_bytes(blob)
    meta = dict(
        **model.format_for(arm),
        weights=digest(blob),
        context=model.inputs(),
        recipe=dict(seed=model.SEED, epochs=2, batch_size=model.BATCH),
        epoch=1,
        threshold=60,
        history=[
            dict(epoch=k, threshold=60, iou=0.65, objective=2.0, mae_m=0.05)
            for k in (1, 2)
        ],
    )
    (folder / "model.json").write_bytes(canonical(meta) + b"\n")
    return meta


@pytest.mark.parametrize("arm", project.KINDS)
def test_frozen_network(tmp_path, arm):
    doc = checkpoint(tmp_path, arm)
    net = model.Model.load(tmp_path, arm)
    layers = np.zeros((2, *features.SHAPE), "f4")
    layers[1, project.RAY] = 1
    result = net.batch(layers, np.ones(2, bool))
    assert np.array_equal(result.risk[0], result.risk[1]) == (arm == "measured")
    empty = net.image(np.zeros(project.S.SHAPE, "u2"))
    assert not empty.raised.any() and not empty.height.any()
    with pytest.raises(ValueError):
        model.Model.load(tmp_path, "five")
    doc["epoch"] = 2
    (tmp_path / "model.json").write_bytes(canonical(doc) + b"\n")
    with pytest.raises(ValueError, match="development selection"):
        model.Model.load(tmp_path)
    (tmp_path / "weights.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        model.Model.load(tmp_path)


def test_scene_draws_agree_with_reference():
    rng = np.random.default_rng(5)
    a, b, c, d, e = [rng.integers(1, 30, (47, 11)) for _ in range(5)]
    ref = metrics.paired(
        dict(context=a, tuned=b, local=c, fused=d, single=e), samples=363
    )
    obs = evaluate.paired(dict(rays=a, tuned=b, local=c, five=d, single=e), samples=363)
    for k, v in ref.items():
        assert obs[k.replace("context", "rays").replace("fused", "five")] == v
    a[:, 1] = 0
    assert (
        evaluate.paired(dict(rays=a, tuned=b), 32)["rays_vs_tuned.iou"]["interval95"]
        is None
    )


def test_detect_different_scenes():
    q = SimpleNamespace(
        single=np.zeros((2, 1)),
        height=np.zeros((2, 1)),
        spec=dict(part="test", source="ref", seed=903127, groups=96),
    )
    p = SimpleNamespace(**vars(q))
    evaluate.align(p, q, "test", True)
    with pytest.raises(ValueError):
        evaluate.align(p, q, "test", False)
    p.single = q.single + 1
    with pytest.raises(ValueError):
        evaluate.align(p, q, "test", True)


def test_driving_counts_and_changed_inputs():
    switched = np.array([True, False, True, False])
    a = dict(
        declined=switched,
        rerouted=~switched,
        strike=np.zeros(4, bool),
        success=~switched,
        path=[(), (1,), (), (2,)],
    )
    b = dict(
        a,
        declined=np.zeros(4, bool),
        strike=np.ones(4, bool),
        success=np.zeros(4, bool),
        path=[(0,)] * 4,
    )
    e = driving_score.transitions(a, b)["events"]
    assert (
        e["avoided_parked"] == [0, 2]
        and e["avoided_arrived"] == [1, 3]
        and e["path_changes"] == 4
    )
    x = {
        k: np.zeros(2)
        for k in ("origin", "poses", "up", "gyro", "disparity", "support", "motion")
    }
    row = dict(
        index=0,
        arms={drive.METHOD: dict(summary=dict(knots_m=None), fingerprint="f")},
        views="v",
    )
    origins, outputs = {}, {}
    driving_score.check_pair(origins, outputs, x, row)
    x["motion"][0] = 0.1
    with pytest.raises(ValueError, match="same reference"):
        driving_score.check_pair(origins, outputs, x, row)
    x["support"][0] = 0.2
    with pytest.raises(ValueError, match="unpaired"):
        driving_score.check_pair(origins, outputs, x, row)
