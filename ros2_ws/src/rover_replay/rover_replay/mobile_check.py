"""Independent offline readback of the load ledger and 20 ms applied drive ticks."""

from __future__ import annotations
import math

from .clock import Stamp
from .exchange_check import require
from .manip.custody import Assignment, Load, Transfer
from .manip_exchange import _trim, _hold
from .records import Journal, canonical, digest, finite, natural, parse
from .tape import play


def _code(value):
    return digest(canonical(value))


def check(summary, record, samples, raw, profile):
    require(
        summary["scope"] == "synthetic-mobile-load"
        and summary["approval"] is False
        and record["base"] == "transport"
        and summary["seed"] == record["seed"],
        "mobile profile",
    )
    require(
        summary["transfer_sha256"] == _code(record)
        and summary["samples_sha256"] == _code(samples)
        and record["inputs_sha256"] == _code(record["inputs"])
        and record["hold_sha256"] == _code(record["hold"])
        and record["ledger_sha256"] == _code(record["ledger"]),
        "mobile digest",
    )
    require(
        digest(record["survey_csv"].encode("ascii")) == record["calibration_sha256"],
        "mobile calibration",
    )
    order = Assignment(**record["ledger"]["order"])
    require(
        order.mass_kg == record["mass_kg"]
        and order.item == "case-A"
        and order.source == "rack-A"
        and order.destination == "zone-B",
        "mobile order",
    )
    transfer = Transfer(order, 1, capacity_kg=0.25, grip="parallel")
    route = summary["route"]
    start = summary["drive_epoch_ms"]
    if route is None:
        require(
            start is None and not raw and not samples and not record["departed"],
            "unexpected trip",
        )
        end = -1
        readback = []
    else:
        natural(start, 1)
        require(
            record["departed"] is True and route["journal_sha256"] == digest(raw),
            "route digest",
        )
        require(Journal.check(raw, profile).run.seed == summary["seed"], "route run")
        end = start + natural(route["elapsed_ms"])
        events = [parse(line) for line in raw.splitlines()[1:-1]]
        readback = [
            x for x in events if x["source"] == "model" and x["kind"] == "readback"
        ]
        require(
            len(readback) == len(samples) == (end - start) // 20 + 1, "route coverage"
        )
        arrived = any(
            x["source"] == "executive" and x["kind"] == "verified" for x in events
        )
        require(arrived is route["verified"], "arrival evidence")
    frames = iter(record["inputs"])
    current = next(frames, None)

    def apply(driving):
        nonlocal current
        require(current and not transfer.terminal, "terminal transfer")
        x = current["observation"].copy()
        if driving:
            require(current["action"] == "travel", "arm movement")
        require(x["stationary_base"] is (not driving), "base feedback")
        x["stamp"] = Stamp(**x["stamp"])
        transfer.apply(natural(current["ms"]), current["action"], Load(**x))
        current = next(frames, None)

    while current and (start is None or current["ms"] <= start):
        if current["action"] == "depart":
            require(current["ms"] == start, "departure clock")
        apply(False)
    loss = None
    applied = 0
    if start is not None:
        require(
            transfer.phase == "carrying" and transfer.possession == "retained",
            "departure witness",
        )
    for i, (event, sample) in enumerate(zip(readback, samples)):
        ms = i * 20
        now = start + ms
        require(
            event["ms"] == ms == sample[0]
            and len(sample) == 9
            and finite(*sample[2:8]),
            "carrier time",
        )
        if loss is None:
            require(sample[1] == now, "arm time")
            if current and current["ms"] <= now:
                require(current["ms"] == now, "unpaired load")
                apply(True)
            else:
                transfer.tick(now)
            if transfer.terminal:
                loss = ms
        else:
            require(sample[1] == start + loss, "untrusted load continuation")
        if loss is None:
            if transfer.phase != "carrying" or transfer.possession != "retained":
                raise ValueError("lost possession")
        require(sample[8] is (loss is None), "interlock divergence")
        out = event["data"]["applied"]
        require(len(out) == 2 and finite(*out), "drive readback")
        if any(out):
            applied += 1
            require(
                loss is None and event["data"]["expires"] > ms, "unqualified movement"
            )
    require(
        loss == summary["loss_ms"]
        and summary["retention_failed"] is (loss is not None)
        and summary["applied_after_loss"] is False,
        "load fault",
    )
    while current:
        require(
            route and route["verified"] and current["ms"] > end,
            "release without arrival",
        )
        apply(False)
    stop = record["stop_event"]
    if stop:
        require(
            stop["ms"] == record["elapsed_ms"] and not transfer.terminal, "plant stop"
        )
        if stop["reason"] == "route_not_verified":
            require(route and not route["verified"] and stop["ms"] == end, "route stop")
        transfer.stop(stop["reason"])
    require(
        transfer.terminal and _code(transfer.receipt()) == record["ledger_sha256"],
        "mobile custody",
    )
    require(
        transfer.phase == record["outcome"] == summary["transfer"]
        and transfer.reason == record["reason"] == summary["reason"]
        and transfer.possession == summary["possession"] == record["possession"],
        "mobile transfer",
    )
    from .manip.seat import correction

    require(type(summary.get("adapt", False)) is bool, "seat profile")
    version = record.get("seating_profile", "seat-1")
    require(
        version in ("seat-1", "seat-2")
        and version == summary.get("seating_profile", "seat-1"),
        "seating version",
    )
    if version == "seat-2":
        series = record["deck_samples_n"]
        require(
            isinstance(series, list)
            and all(finite(v) and v >= 0 for v in series)
            and max(series, default=None)
            == record["peak_deck_n"]
            == summary["peak_deck_n"],
            "seating force",
        )
        if "gentle" in summary or "gentle" in record:
            soft = summary["gentle"]
            require(
                type(soft) is bool
                and soft is record["gentle"]
                and (not soft or summary["adapt"]),
                "descent profile",
            )
            pause = record["pause_ms"]
            lower = next(
                (f["ms"] for f in record["inputs"] if f["action"] == "lower"), None
            )
            if soft and lower is not None:
                require(pause is not None and lower - pause >= 1320, "braking interval")
            if pause is not None:
                require(
                    soft
                    and any(
                        f["ms"] == pause and f["action"] == "lowering"
                        for f in record["inputs"]
                    ),
                    "descent evidence",
                )
        if "gentle" in record or "deck_start_ms" in record:
            start_ms = record["deck_start_ms"]
            arrival = next(
                (x["ms"] for x in record["inputs"] if x["action"] == "arrive"), None
            )
            if series:
                require(
                    start_ms == arrival
                    and start_ms is not None
                    and record["dt"] == 0.002
                    and start_ms + 2 * len(series) == record["elapsed_ms"],
                    "seating extent",
                )
            else:
                require(start_ms is None, "unexpected descent")
        if transfer.phase == "verified":
            require(len(series) >= 50 and max(series) > 0, "missing support trace")
    adjusted = 0.0
    if route and route["verified"] and loss is None and summary.get("adapt", False):
        try:
            adjusted = correction(record["inputs"], start, end, profile=version)
        except ValueError as e:
            require(
                transfer.reason == str(e) and record["elapsed_ms"] == end,
                "seat failure",
            )
    require(
        record.get("seat_m", 0.0) == summary.get("seat_m", 0.0) == adjusted,
        "seat mismatch",
    )
    _trim(record, record["ledger"])
    success = transfer.phase == "verified"
    if success:
        require(
            all(_hold(record))
            and route["verified"]
            and applied > 0
            and not record["unintended_contact"]
            and min(x[7] for x in samples) >= 0.040
            and math.isclose(
                record["final_error_m"],
                record["inputs"][-1]["observation"]["miss_m"],
                abs_tol=1e-9,
            ),
            "unconfirmed placement",
        )
    require(summary["verified"] is (success and not summary["unsafe"]), "mobile result")
    return dict(
        ticks=len(samples),
        applied=applied,
        loss_ms=loss,
        verified=summary["verified"],
        phase=transfer.phase,
    )


def verify(folder, profile):
    def read(*parts):
        path = folder
        for name in parts:
            path = path / name
            if path.is_symlink():
                raise ValueError("mobile link")
        require(path.is_file() and path.stat().st_size <= 160_000_000, "mobile extent")
        return path.read_bytes()

    summary = parse(read("summary.json"))
    raw = b""
    if summary["route"] is not None:
        receipt = parse(read("route", "receipt.json"))
        expected = {"evaluation.json", "journal.jsonl", "summary.json", "sensors.jsonl"}
        require(set(receipt["files"]) == expected, "route artifacts")
        items = {k: read("route", k) for k in expected}
        require(
            receipt["files"] == {k: digest(v) for k, v in items.items()},
            "route artifact digest",
        )
        require(
            _code(summary["route"]) == _code(parse(items["summary.json"])),
            "route summary",
        )
        raw = play(items["sensors.jsonl"], profile)
        require(raw == items["journal.jsonl"], "route journal")
    else:
        require(not (folder / "route").exists(), "unexpected route")
    audit = check(
        summary, parse(read("transfer.json")), parse(read("samples.json")), raw, profile
    )
    require(summary["audit"] == audit, "receipt mismatch")
    return audit
