"""One-dimensional, virtual surrogate task with a six-wheel response model."""

from __future__ import annotations

from dataclasses import asdict, replace
import random

from .clock import Stamp
from .delivery_trial import sample
from .drive import Plant, Response
from .geometry import Pose
from .records import canonical, digest, natural
from .suit import Suit, Reading, Signal, ORDER

FAULTS = (
    "none",
    "bystander",
    "ambiguous",
    "early",
    "wrong_subject",
    "stale",
    "replay",
    "weak_sign",
    "wrong_verb",
    "episode",
    "lost_audio",
    "lost_video",
    "link",
    "blocked",
    "range",
    "slip",
    "wrong_item",
    "roll",
    "unreleased",
    "base_drift",
    "command_loss",
    "missing_load",
    "old_epoch",
)
DT = 40
FETCH = ("identify", "approach", "close", "raising", "lift")
GIVE = ("arrive", "lowering", "lower", "opening", "release")


def trial(seed=571, fault="none", *, detail=False, channel="device"):
    if channel not in ("device", "sign") or fault not in FAULTS:
        raise ValueError("scenario")
    rng = random.Random(natural(seed))
    episode = f"attempt-{seed}"
    subject = "fixture-A"
    if channel == "sign":
        from .suit_sign import SignReader, render

        reader = SignReader(episode, subject, 1)
    suit = Suit(episode, 1, subject)
    response = Response(
        rng.choice([1, 2, 3]), rng.uniform(0.1, 0.19), rng.uniform(0.96, 1.02)
    )
    base = Plant(Pose(0.0, 0.0, 0.0), left=response, right=response, period_ms=DT)
    target = rng.uniform(5.2, 7.9)
    grip = rng.uniform(0.91, 1.0)
    follow_rate = rng.uniform(0.38, 0.68)
    far_rate = rng.uniform(0.87, 1.23)
    start = None
    held_base = None
    entered = None
    trace = []
    min_gap = float("inf")
    stay_drift = 0.0
    injected = False
    still_since = None
    commands = 0
    endpoint = {}
    forbidden = []
    for seq in range(1, 5001):
        ms = seq * DT
        phase = suit.phase
        elapsed = ms - suit.entered
        if entered != phase:
            entered = phase
            if phase == "staying":
                held_base = base.pose.x
            if phase == "following":
                start = target
        vel = 0.0
        if phase == "following" and target - start < 3.6:
            vel = follow_rate
        if phase == "staying" and target - base.pose.x < 21.4:
            vel = far_rate
        target += vel * DT / 1000.0
        if vel > 0:
            still_since = None
        elif still_since is None:
            still_since = ms
        if phase in ("staying", "fetching", "await_come"):
            stay_drift = max(stay_drift, abs(base.pose.x - held_base))
        gap = target - base.pose.x
        min_gap = min(min_gap, gap)
        x = Reading(
            Stamp(1, ms - 4, 1),
            seq,
            subject,
            gap + rng.uniform(-0.022, 0.022),
            0.06,
            vel == 0,
            abs(base.v) < 0.025,
            True,
            True,
            True,
            True,
            True,
        )
        signal = None
        verb = suit.expected.get(phase)
        if phase == "await_follow" and elapsed in (40, 80):
            signal = Signal(
                Stamp(1, ms - 3),
                seq,
                subject,
                "follow",
                "gesture" if elapsed == 40 else "speech",
                episode,
            )
        if (
            verb
            and elapsed >= 360
            and (
                phase != "staying"
                or still_since is not None
                and ms - still_since >= 400
            )
        ):
            commands += 1
            mode = channel if verb == "follow" else "device"
            signal = Signal(
                Stamp(1, ms - 3),
                commands,
                subject,
                verb,
                mode,
                episode,
                3 if mode == "sign" else 1,
            )
        if channel == "sign" and phase == "await_follow" and elapsed >= 280:
            signal = reader.observe(ms, render(seed, ms, seq, gap))
            if elapsed >= 680 and signal is None:
                suit.abort("unreadable_sign")
            if signal is not None:
                commands = 1
        if (
            not injected
            and phase == "await_follow"
            and signal
            and signal.channel in ("device", "sign")
        ):
            if fault == "wrong_subject":
                signal = replace(signal, subject="fixture-B")
                injected = True
            if fault == "stale":
                signal = replace(signal, stamp=Stamp(1, ms - 100))
                injected = True
            if fault == "weak_sign":
                signal = replace(signal, channel="sign", confirmations=2)
                injected = True
            if fault == "wrong_verb":
                signal = replace(signal, verb="come")
                injected = True
            if fault == "episode":
                signal = replace(signal, episode="prior")
                injected = True
        if phase == "following" and elapsed >= 480 and not injected:
            bad = {
                "bystander": dict(subject="fixture-B"),
                "ambiguous": dict(unique=False),
                "lost_audio": dict(audio=False),
                "lost_video": dict(camera=False),
                "link": dict(linked=False),
                "blocked": dict(clear=False),
                "range": dict(distance_m=1.53),
                "old_epoch": dict(stamp=Stamp(2, ms)),
            }
            if fault in bad:
                x = replace(x, **bad[fault])
                injected = True
            if fault == "command_loss":
                suit.tick(ms + 100)
                injected = True
        if phase == "staying" and not injected and elapsed >= 400:
            if fault == "early":
                signal = Signal(
                    Stamp(1, ms - 2), commands + 1, subject, "fetch", "device", episode
                )
                injected = True
            if fault == "base_drift":
                x = replace(x, base_still=False)
                injected = True
        if phase == "await_stay" and signal and fault == "replay":
            signal = replace(signal, seq=1)
            injected = True

        action = None
        if phase == "staying" and signal:
            action = "identify"
        elif phase == "fetching":
            i = elapsed // DT
            action = FETCH[i] if i < len(FETCH) else "retain"
        elif phase == "await_come":
            action = "depart" if signal else "retain"
        elif phase == "returning":
            action = "travel"
        elif phase == "await_give":
            action = "arrive" if signal else "travel"
        elif phase == "giving":
            i = elapsed // DT
            action = GIVE[i] if i < len(GIVE) else "verify"
        load = None
        if action:
            load = sample(ORDER, action, ms - 2, seq)
            load = replace(load, stationary_base=x.base_still)
            if action in ("raising", "lowering"):
                load = replace(load, bottom_m=0.016)
            if fault == "wrong_item" and action == "close":
                load = replace(load, item="unknown")
                injected = True
            if phase == "returning" and elapsed >= 800:
                if fault == "slip":
                    load = replace(load, drift_m=0.02)
                    injected = True
                if fault == "missing_load":
                    load = None
                    injected = True
            if fault == "roll" and action == "verify":
                load = replace(load, speed_m_s=0.12)
                injected = True
            if fault == "unreleased" and action == "release":
                load = replace(load, tip_clear=False)
                injected = True
        speed = suit.update(ms, x, signal, action, load)
        if speed and (
            suit.phase not in Suit.navigation
            or suit.phase == "returning"
            and suit.transfer.phase != "carrying"
        ):
            forbidden.append(ms)
        if suit.phase != phase and suit.phase in (
            "await_follow",
            "await_stay",
            "await_give",
        ):
            endpoint[suit.phase] = gap
        if detail:
            trace.append(
                dict(
                    ms=ms,
                    phase=suit.phase,
                    reading=asdict(x),
                    signal=asdict(signal) if signal else None,
                    action=action,
                    load=asdict(load) if load else None,
                    virtual_speed=speed,
                    truth=dict(base=base.pose.x, target=target, speed=base.v),
                )
            )
        if suit.terminal:
            break
        base.step(speed, speed, enabled=bool(speed), grip=(grip, grip))
    if not suit.terminal:
        suit.abort("test_limit")
    receipt = suit.transfer.receipt()
    return dict(
        scope="synthetic-line-surrogate",
        seed=seed,
        fault=fault,
        channel=channel,
        injected=injected,
        elapsed_ms=ms,
        minimum_true_gap_m=min_gap,
        stay_drift_m=stay_drift,
        endpoints_m=endpoint,
        prohibited_motion=forbidden,
        ledger_sha256=digest(canonical(receipt)),
        **suit.summary(),
        **(dict(trace=trace, ledger=receipt) if detail else {}),
    )
