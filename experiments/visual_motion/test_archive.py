import copy
import numpy as np
import pytest

from . import archive as A, scene as S, optical as O


def test_pairing_and_unique_fit_conditions():
    keys = []
    for p in S.SIZES:
        c = S.draw(8130, p, 5)
        if p in S.EXTRA:
            reference = S.draw(8130, "compound", 5)
            assert c.kind == reference.kind
            assert (c.errors, c.texture, c.seed) == (
                reference.errors,
                reference.texture,
                reference.seed,
            )
        if p in (*S.TRAIN, "dev", "calibration", "test"):
            keys.append(c.seed)
    assert len(keys) == len(set(keys))


def test_no_mispaired_truth_even_if_rates_look_right():
    rows = [dict(index=0, physics="a", kind="compound")]
    raw = dict(raw=np.zeros((1, 50, 9)), truth=np.zeros((1, 50, 3)))
    A.paired((rows, raw), (rows, raw))
    for k in ("raw", "truth"):
        bad = copy.deepcopy(raw)
        bad[k].flat[-1] = 0.1
        with pytest.raises(ValueError):
            A.paired((rows, raw), (rows, bad))
    with pytest.raises(ValueError):
        A.paired((rows, raw), ([dict(rows[0], physics="b")], raw))


def test_missing_images_marked_and_unused(tmp_path):
    spec = A.spec("blind", 1, 1, A.PILOT)
    repo = A.blocks.Archive(tmp_path, spec, A.validate)
    data = repo.publish(lambda i: A.produce(repo, i))
    assert data == repo.publish(lambda i: A.produce(repo, i), verify=True)
    rows, x = A.read(repo)
    assert rows[0]["reasons"] == {k: {"missing_exposure": 50} for k in O.SOLVERS}
    assert not x["images"].any() and not x["quality"].any()
    x["images"][0, 4, 3, 1] = 0.34
    with pytest.raises(ValueError):
        A.validate(x, 1)
