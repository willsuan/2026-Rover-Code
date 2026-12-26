"""Selection, lossless display pixels and offline packaging."""

from base64 import b64decode

import cv2
import numpy as np
import pytest

from . import replay, review, scenes


def test_case_ranking_includes_typical_and_adverse_outcomes():
    groups = np.tile(np.repeat(scenes.GROUPS, 32), 3)
    x = np.zeros((len(groups), 7, len(replay.METHODS), 50))
    loop = np.full((len(groups), 7, 50), -1.0)
    x[groups == "hard", 1, 0, -1] = np.arange(96) * 0.001
    x[61, 1, 0, -1] = 2.0
    x[105, 5, 0, -1] = 0.25
    x[91, 4, -1, -1] = 0.35
    loop[31, 2, 17] = 0.7
    cards = review.choose(groups, x, loop)
    assert [c.tab for c in cards] == [
        "Glare",
        "Typical",
        "Sweep",
        "Veil",
        "Obstruction",
        "Blank",
        "Missing",
        "Clean",
        "Regression",
    ]
    assert cards[0].index == cards[7].index == 223
    assert cards[1].index in (111, 112)
    assert cards[2].index == 31
    assert cards[5].index == cards[6].index == 105
    assert cards[8].index == 91 and cards[8].view == "obstruction"
    x[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        review.choose(groups, x, loop)


def test_lossless_pixel_pack_and_scheduled_focus():
    rng = np.random.default_rng(18953)
    frames = rng.integers(0, 255, (26, 2, 120, 192), dtype=np.uint8)
    frames[7, 1, 16:80, :] = 255
    uri = review.sprite(frames[:, 1])
    encoded = np.frombuffer(b64decode(uri.split(",")[1]), dtype=np.uint8)
    raw = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    for i in range(26):
        y, x = divmod(i, 13)
        np.testing.assert_array_equal(
            raw[120 * y : 120 * (y + 1), 192 * x : 192 * (x + 1)], frames[i, 1]
        )
    with pytest.raises(ValueError):
        review.sprite(frames[:25, 0])
    q = np.zeros((51, 2))
    q[14, 0] = 1.0
    closure = np.full(50, -1.0)
    closure[13] = 0.45
    images = dict(received=frames, present=np.ones(26, bool))
    for v in ("glare", "sweep"):
        assert review.focus(v, images, q, closure, np.zeros(50)) == (14, 1)
    frames[5:9] = 255
    images["present"][5:9] = False
    for v in ("blank", "gap"):
        assert review.focus(v, images, q, closure, np.zeros(50))[0] == 12


def test_offline_review_template_contains_only_escaped_data():
    data = dict(
        format="exposure-review-1", scope="synthetic", cards=["</script><iframe>"]
    )
    raw = review.render(data)
    assert b"<iframe>" not in raw and b"__CASES__" not in raw
    assert b"<script src" not in raw and b"connect-src 'none'" in raw
    assert raw.count(b"</script>") == 2
    assert b"/* STYLES */" not in raw and b"/* SCRIPT */" not in raw
    with pytest.raises(ValueError):
        review.render(dict(data, scope="recorded"))


def test_held_csv_uses_every_group_reader_and_view():
    from . import table

    values = dict(
        mean_m=0.012344,
        p95_m=0.021655,
        worst_m=0.2,
        over80=1,
        over200=0,
        path_m=0.001,
        between_m=0.00101,
        worst_step_m=0.456,
    )
    trial = dict(motions=96, views=1, scores={m: values for m in replay.METHODS})
    report = dict(
        format="exposure-comparison-1",
        scope="synthetic",
        groups={g: {v: trial for v in scenes.VIEWS} for g in scenes.GROUPS},
    )
    raw = table.panel(report)
    rows = raw.splitlines()
    assert len(rows) == 127
    assert rows[1] == b"hard,clean,stacked,96,12.34,21.66,200.00,1,0,1.00,1.01,456.00"
    assert rows[-1].startswith(b"ordinary,gap,adaptive,")
    with pytest.raises(ValueError):
        table.panel(dict(report, scope="recorded"))
    trial["motions"] = 95
    with pytest.raises(ValueError):
        table.panel(report)
