"""Reconstruct an offline transfer action from a fixed-base physics capture.

No action server or transport. The independently replayed custody log alone
cannot release the arm. Require measured post-hold rest and placement too.
"""

from __future__ import annotations

import math
from dataclasses import replace

from .clock import Stamp
from .delivery_trial import FIRST
from .exchange_check import require
from .executive import Executive, Proof, Phase
from .manip.calibration import calibrate
from .manip.custody import Load, Transfer
from .manip.jaw import JawLoop
from .records import Run, Journal, canonical, digest, finite, natural, parse

DEADLINE_MS = 60000
TASK = "fixture-transfer"


def _code(payload):
    return digest(canonical(payload))


def _replay(record):
    """Re-evaluate each transition from the observation, not its reported state."""
    require(
        record["scope"] == "synthetic-arm-and-free-load" and record["base"] == "fixed",
        "fixed fixture",
    )
    data = record["survey_csv"].encode("ascii")
    require(
        len(data) <= 128000 and digest(data) == record["calibration_sha256"], "survey"
    )
    calibrate(data)
    for key in ("inputs", "ledger", "hold"):
        require(_code(record[key]) == record[key + "_sha256"], "capture digest")
    order = replace(FIRST, mass_kg=record["mass_kg"])
    transfer = Transfer(order, 1, capacity_kg=0.25, grip="parallel")
    frames = record["inputs"]
    trace = record["trace"]
    require(
        0 < len(frames) == len(trace) <= 5000 and frames[0]["action"] == "identify",
        "transfer length",
    )
    end = natural(record["elapsed_ms"], 1, DEADLINE_MS - 301)
    dest = record["destination"]
    require(len(dest) == 3 and finite(*dest), "destination")
    for row, line in zip(frames, trace):
        require(not transfer.terminal and natural(row["ms"]) <= end, "terminal input")
        raw = row["observation"].copy()
        raw["stamp"] = Stamp(**raw["stamp"])
        x = Load(**raw)
        require(x.stationary_base is True, "base moved")
        require(
            len(line) == 13
            and list(line[:2]) == [row["ms"], row["action"]]
            and finite(*line[2:])
            and list(line[-3:]) == [x.bottom_m, x.drift_m, x.load_n],
            "trace feedback",
        )
        if x.miss_m is not None:
            require(
                math.isclose(math.dist(line[5:7], dest[:2]), x.miss_m, abs_tol=1e-9),
                "placement feedback",
            )
        transfer.apply(row["ms"], row["action"], x)
    stop = record["stop_event"]
    if stop is not None:
        require(
            not transfer.terminal
            and stop["ms"] == end
            and stop["reason"]
            in (
                "tracking",
                "pad_hit_table",
                "pad_hit_other_part",
                "obstacle_contact",
                "trim_feedback",
            ),
            "plant stop",
        )
        transfer.stop(stop["reason"])
    else:
        require(frames[-1]["ms"] == end, "missing final sample")
    restored = transfer.receipt()
    require(
        transfer.terminal and _code(restored) == record["ledger_sha256"],
        "custody mismatch",
    )
    require(
        (record["reason"], record["outcome"], record["possession"])
        == (transfer.reason, transfer.phase, transfer.possession),
        "outcome mismatch",
    )
    require(len(restored["events"]) == len(frames), "missing event")
    if transfer.phase == "verified":
        require(
            transfer.possession == "empty"
            and record["unintended_contact"] is False
            and record["departed"] is True
            and finite(record["carry_clearance_m"])
            and record["carry_clearance_m"] >= 0.040
            and math.isclose(
                record["final_error_m"],
                frames[-1]["observation"]["miss_m"],
                abs_tol=1e-9,
            ),
            "missing release evidence",
        )
    return restored


def _trim(record, ledger):
    if record.get("effort_setpoint_n") is None:
        require(
            not record.get("jaw_feedback") and not record.get("peak_trim_m"),
            "unexpected trim",
        )
        return
    control = JawLoop(record["effort_setpoint_n"])
    require(isinstance(record["jaw_feedback"], list), "jaw records")
    samples = iter(record["jaw_feedback"])
    missing = object()
    for frame, event in zip(record["inputs"], ledger["events"]):
        if event["after"] in ("held", "verified") or control.releasing:
            break
        if control.last is None and frame["action"] != "close":
            continue
        sample = next(samples, None)
        require(sample and frame["ms"] == sample["ms"], "jaw feedback time")
        raw = frame["observation"]
        try:
            actual = control.update(
                sample["ms"],
                sample["left_n"],
                sample["right_n"],
                contact=raw["left"] and raw["right"],
                release=frame["action"] == "lower",
            )
        except ValueError as exc:
            require(
                record["stop_event"] == dict(ms=frame["ms"], reason=str(exc))
                and sample["trim_m"] is None,
                "jaw failure",
            )
            break
        require(
            actual == sample["trim_m"]
            and max(abs(sample["left_n"]), abs(sample["right_n"]))
            <= record["peak_jaw_n"],
            "jaw feedback",
        )
    require(
        next(samples, missing) is missing and control.peak == record["peak_trim_m"],
        "trim samples",
    )
    require((record["reason"] == "trim_feedback") == control.held, "trim status")


def _hold(record):
    samples = record["hold"]
    require(len(samples) <= 15, "post-hold length")
    stationary = []
    placed = []
    for i, row in enumerate(samples, 1):
        require(row["ms"] == record["elapsed_ms"] + 20 * i, "post-hold time")
        ok = True
        for key, n, limit in (
            ("arm_rad_s", 5, 0.005),
            ("jaw_m_s", 2, 0.001),
            ("item_m_s", 3, 0.003),
            ("item_rad_s", 3, 0.03),
        ):
            x = row[key]
            require(len(x) == n and finite(*x), "velocity")
            ok &= math.hypot(*x) <= limit
        center = row["center_m"]
        require(
            len(center) == 3
            and finite(
                *center, row["miss_m"], row["bottom_m"], row["load_n"], row["speed_m_s"]
            )
            and math.isclose(
                math.dist(center[:2], record["destination"][:2]),
                row["miss_m"],
                abs_tol=1e-9,
            )
            and math.isclose(
                math.hypot(*row["item_m_s"]), row["speed_m_s"], abs_tol=1e-9
            ),
            "post-hold position",
        )
        stationary.append(ok and row["unintended_contact"] is False)
        placed.append(
            row["open"] is True
            and row["tip_clear"] is True
            and row["left"] is False
            and row["right"] is False
            and -0.002 <= row["bottom_m"] <= 0.002
            and 0 <= row["load_n"] < 0.20 * 9.81 * record["mass_kg"]
            and row["miss_m"] <= 0.045
        )
    return len(samples) == 15 and all(stationary[-6:]), len(samples) == 15 and all(
        placed[-6:]
    )


def inspect(record, profile, *, cdr=False):
    ledger = _replay(record)
    _trim(record, ledger)
    still, placed = _hold(record)
    code = _code(record)
    log = Journal(
        Run("transfer-" + code[:24], 1, record["seed"], "fixture", profile.sha256)
    )
    ex = Executive(log)
    events = ledger["events"]
    action = None
    native = None
    reason = ledger["reason"]
    phase = "blocked"
    if events[0]["after"] == "grasp":
        generation = ex.start(
            events[0]["ms"], TASK, "transfer", DEADLINE_MS, origin="fixture"
        )
        goal = dict(
            run_id=log.run.run_id,
            clock_epoch=1,
            permit_generation=generation,
            task_id=TASK,
            skill="transfer",
            tool_id="parallel",
            calibration_id=record["calibration_sha256"],
            target_observation_id=events[0]["observation_sha256"],
            timeout=dict(sec=DEADLINE_MS // 1000, nanosec=0),
        )
        feedback = []
        for frame, event in zip(record["inputs"], events):
            require(ex.permits(event["ms"], TASK, generation), "permit expired")
            x = frame["observation"]
            fields = dict(
                phase=event["after"],
                reference_valid=x["referenced"],
                base_stationary=x["stationary_base"],
                retention_verified=event["possession"] == "retained"
                and event["after"] in ("ready", "carrying", "placing"),
                latest_observation_id=event["observation_sha256"],
            )
            feedback.append(dict(ms=event["ms"], fields=fields))
        end = record["elapsed_ms"]
        result = None
        if ledger["phase"] == "verified":
            ex.verify(end, TASK)
            if still and placed:
                now = end + 300
                stamp = Stamp(1, now)
                rest = Proof(
                    TASK,
                    generation,
                    stamp,
                    "rest",
                    _code([r["arm_rad_s"] + r["jaw_m_s"] for r in record["hold"][-6:]]),
                    True,
                )
                position = Proof(
                    TASK,
                    generation,
                    stamp,
                    "placement",
                    _code([r["center_m"] for r in record["hold"][-6:]]),
                    True,
                )
                require(
                    ex.acknowledge(now, TASK, rest, position) == Phase.VERIFIED,
                    "acknowledgment",
                )
                result = dict(
                    outcome=1,
                    reason="verified",
                    evidence_ids=[
                        record["ledger_sha256"],
                        record["hold_sha256"],
                        rest.sample_id,
                        position.sample_id,
                    ],
                )
                reason = "verified"
            else:
                reason = "unconfirmed_rest" if not still else "unconfirmed_placement"
        else:
            # Preserve resource locks when possession is uncertain.
            ex.cancel(end, TASK, reason)
        phase = ex.tasks[TASK].phase.value
        action = dict(goal=goal, feedback=feedback, result=result)
        if cdr:
            from rover_interfaces.action import Manipulate
            from .native_exchange import check_action

            require(Manipulate.Result.VERIFIED == 1, "result code")
            native = check_action(Manipulate, action)
    raw = log.data()
    require(Journal.check(raw, profile).data() == raw, "executive replay")
    return dict(
        schema="manipulation-exchange-v1",
        scope="offline-synthetic",
        capture_sha256=code,
        phase=phase,
        reason=reason,
        resources=sorted(ex.locks),
        stationary=still,
        placed=placed,
        approval=False,
        journal=[parse(line) for line in raw.splitlines()],
        action=action,
        native=native,
    )
