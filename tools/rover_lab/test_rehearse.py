"""Manifest and scoring predicates for independent synthetic stations."""

import pytest
from rover_replay.records import canonical
from rehearse import inventory, recipe, verify, check_keyboard, check_suit


def put(path, data):
    path.write_bytes(canonical(data) + b"\n")


def test_new_receipt_is_excluded_but_subreceipts_are_bound(tmp_path):
    assert inventory(tmp_path) == {}
    put(tmp_path / "receipt.json", dict(artifacts={}))
    (tmp_path / "station").mkdir()
    put(tmp_path / "station" / "receipt.json", {"n": 1})
    assert list(inventory(tmp_path)) == ["station/receipt.json"]
    with pytest.raises(ValueError, match="files changed"):
        verify(tmp_path)
    with pytest.raises(ValueError):
        recipe(False, "nominal")
    with pytest.raises(ValueError):
        recipe(55, "other")


def test_do_not_follow_links(tmp_path):
    put(tmp_path / "source.json", dict())
    (tmp_path / "alias").symlink_to("source.json")
    with pytest.raises(ValueError, match="link"):
        inventory(tmp_path)


def test_keyboard_requires_feedback_after_contact(tmp_path):
    r = recipe(21, "nominal")
    code = r["code"]
    row = dict(
        seed=r["seed"],
        code=code,
        confirmed=code,
        elapsed_ms=50,
        outcome="verified",
        reason="",
        fault="none",
        contacts=[[i * 10, k] for i, k in enumerate(code)],
        confirmed_at=[[i * 10 + 1, code[: i + 1]] for i in range(len(code))],
    )
    put(tmp_path / "keyboard.json", row)
    assert check_keyboard(tmp_path, r)[:2] == (True, True)
    row["confirmed_at"][1][0] = 1
    put(tmp_path / "keyboard.json", row)
    assert check_keyboard(tmp_path, r)[:2] == (True, False)


def test_device_cannot_substitute_for_observed_sign(tmp_path):
    from rover_replay.suit_trial import trial

    r = recipe(22, "nominal")
    for mode in ("device", "sign"):
        put(
            tmp_path / ("suit-" + mode + ".json"),
            trial(r["seed"], channel=mode, detail=True),
        )
    assert check_suit(tmp_path, r)[:2] == (True, True)
    fake = trial(r["seed"], channel="device", detail=True)
    fake["channel"] = "sign"
    put(tmp_path / "suit-sign.json", fake)
    assert check_suit(tmp_path, r)[:2] == (True, False)
