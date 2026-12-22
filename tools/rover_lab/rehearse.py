"""Cold, disconnected system rehearsal. Each station is an independent simulation.

The outer coordinator sets a reproducible input set. A failed station
cannot authorize the next. Other stations start from a separate reset.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from rover_replay.bench import resource, stop_trace
from rover_replay.cli import preflight
from rover_replay.delivery_trial import trial as delivery, replay, FIRST, SECOND
from rover_replay.instrument_exchange import inspect as reading
from rover_replay.link import compare, BUDGETS
from rover_replay.manip.key_trial import run as keyboard
from rover_replay.manip.service import CONTROLS
from rover_replay.manip_exchange import inspect as inspect_transfer
from rover_replay.mobile import trial as drive
from rover_replay.mobile_check import verify as check_drive
from rover_replay.records import (
    Profile,
    Run,
    Journal,
    canonical,
    digest,
    parse,
    natural,
    seal,
)
from rover_replay.service_trial import trial as service
from rover_replay.site import archive
from rover_replay.site.fixture import visit
from rover_replay.site.report import html
from rover_replay.suit_trial import trial as suit
from grip_depth.transfer_review import replay as tool

SCHEMA = "offline-rehearsal-v1"
CAPABILITIES = {
    "link": (
        "Operator transport",
        "Generated serial queues",
        "No radio, RF environment or operator.",
    ),
    "site": (
        "Two visits",
        "Generated landscape and ambient records",
        "No field readings or reviewer sign-off.",
    ),
    "typing": (
        "Keyboard",
        "Simulated autonomous contact",
        "Calibrated tagged panel only.",
    ),
    "grasp": (
        "Tool transfer",
        "Simulated perception and free contact",
        "Illustrative dimensions, gains and cleared receiving mat.",
    ),
    "approach": (
        "Approach to post",
        "Simulated GNSS and marker navigation",
        "No LED, actual post, visibility or terrain qualification.",
    ),
    "suit": (
        "Follow sequence",
        "Simulated sign or device then device commands",
        "One-dimensional stationary surrogate. No human interaction.",
    ),
    "delivery": (
        "Delivery",
        "Simulated retained carriage and staged custody",
        "Loaded run shared with approach. Second location on the same modeled deck.",
    ),
}
SCRIPTS = ("nominal", "faults")
VERBS = ("follow", "stay", "fetch", "come", "give")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encoded(data):
    return canonical(data) + b"\n"


def load(root, name):
    return parse((root / name).read_bytes())


def inventory(root):
    require(root.is_dir() and not root.is_symlink(), "evidence directory")
    items = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), "unexpected link")
        if p.is_dir():
            continue
        k = p.relative_to(root).as_posix()
        require(p.is_file() and 0 < p.stat().st_size <= 160_000_000, "evidence extent")
        if k != "receipt.json":
            items[k] = dict(bytes=p.stat().st_size, sha256=digest(p.read_bytes()))
    return items


def recipe(seed, script):
    natural(seed, 1, 90000000)
    require(script in SCRIPTS, "script")
    fail = script == "faults"
    return dict(
        run=f"virtual-{seed}-{script}",
        epoch=1,
        seed=seed,
        script=script,
        code=("ROVER", "UTAH", "RIDGE", "FIELD")[seed % 4],
        link="link_loss" if fail else "none",
        carry="host_and_load" if fail else "none",
        keys="display" if fail else "none",
        controls="video" if fail else "none",
        site="gap" if fail else "none",
        suit="wrong_subject" if fail else "none",
        delivery="slip" if fail else "none",
        grasp=dict(
            seed=seed + 45000000,
            label="crossbar" if fail else "pick",
            style="clear",
            case="empty",
        ),
    )


def collect(root, models, recipe):
    profile = Profile.read()
    seed = recipe["seed"]
    run = Run(recipe["run"], 1, seed, "local-review", profile.sha256)
    seal(root / "inputs.json", encoded(recipe))
    seal(root / "preflight.jsonl", preflight(profile, run).data())
    for key, make in (("halt", stop_trace.fixture), ("load", resource.fixture)):
        raw, cfg = make()
        seal(root / "checks" / (key + ".csv"), raw)
        seal(root / "checks" / (key + ".json"), cfg)
    seal(root / "link.json", encoded(compare(seed, recipe["link"])))
    sites = []
    for i in (1, 2):
        # Keep original visit bytes in the archive only.
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "visit"
            visit(src, seed, i, fault=recipe["site"] if i == 2 else "none")
            item = archive.prepare(src)
            archive.publish(root / "sites", item)
            sites.append(item)
    seal(root / "sites" / "index.html", html(sites))
    seal(
        root / "keyboard.json",
        encoded(keyboard(recipe["code"], seed, fault=recipe["keys"], trace=True)),
    )
    seal(
        root / "controls.json",
        encoded(
            [
                service(seed + i, recipe["controls"], control=c, detail=True)
                for i, c in enumerate(CONTROLS)
            ]
        ),
    )
    for channel in ("device", "sign"):
        seal(
            root / ("suit-" + channel + ".json"),
            encoded(suit(seed, recipe["suit"], channel=channel, detail=True)),
        )
    tool(
        root / "grasp",
        models / "head-net",
        models / "surface-net",
        recipe=recipe["grasp"],
    )
    drive(seed, recipe["carry"], profile=profile, folder=root / "carry")
    seal(
        root / "custody.json", encoded(delivery(seed, recipe["delivery"], detail=True))
    )


def check_link(root, r):
    data = load(root, "link.json")
    require(canonical(data) == canonical(compare(r["seed"], r["link"])), "link replay")
    rows = {k: v["aligned"] for k, v in data["profiles"].items()}
    require(set(rows) == set(BUDGETS), "link profiles")
    ok = all(t["continued"] and t["eligible_ms"] > 0 for t in rows.values())
    valid = all(
        t["eligible_ms"] > 0
        and t["stale_eligible_ms"] == 0
        and t["unrequested_resume_ms"] == 0
        for t in rows.values()
    )
    return (
        ok,
        valid and (ok or all(not t["continued"] for t in rows.values())),
        rows,
        ["link.json"],
    )


def check_site(root, r):
    run = "virtual-" + str(r["seed"])
    records = [archive.read(root / "sites", run, "station-" + str(i)) for i in (1, 2)]
    obs = [reading(root / "sites", run, "station-" + str(i)) for i in (1, 2)]
    require(
        html(records) == (root / "sites" / "index.html").read_bytes(), "visit review"
    )
    statuses = [o["reading"] is not None for o in obs]
    valid = (
        len({x.manifest["subject"] for x in records}) == 2
        and statuses[0]
        and (statuses[1] or "ambient.missing" in obs[1]["flags"])
    )
    keys = [f"sites/runs/{run}/visits/station-{i}/1/manifest.json" for i in (1, 2)]
    return (
        all(statuses),
        valid,
        dict(run=run, complete=statuses, flags=[o["flags"] for o in obs]),
        keys + ["sites/index.html"],
    )


def check_keyboard(root, r):
    t = load(root, "keyboard.json")
    code = r["code"]
    require(
        (t["seed"], t["fault"], t["code"]) == (r["seed"], r["keys"], code),
        "keyboard binding",
    )
    pressed = "".join(v[1] for v in t["contacts"])
    complete = t["outcome"] == "verified"
    valid = code.startswith(pressed) and pressed.startswith(t["confirmed"])
    if complete:
        valid &= code == pressed == t["confirmed"] and len(t["confirmed_at"]) == len(
            code
        )
        valid &= all(
            key[0] < edge[0] and edge[1] == code[: i + 1]
            for i, (key, edge) in enumerate(zip(t["contacts"], t["confirmed_at"]))
        )
    else:
        valid &= t["outcome"] == "aborted" and bool(t["reason"])
    return (
        complete,
        valid,
        dict(
            code=code,
            typed=pressed,
            confirmed=t["confirmed"],
            reason=t["reason"],
            elapsed_ms=t["elapsed_ms"],
        ),
        ["keyboard.json"],
    )


def check_suit(root, r):
    files = [f"suit-{mode}.json" for mode in ("device", "sign")]
    states = {}
    valid = True
    for mode, name in zip(("device", "sign"), files):
        s = load(root, name)
        require(
            (s["seed"], s["fault"], s["channel"]) == (r["seed"], r["suit"], mode),
            "suit binding",
        )
        require(digest(canonical(s["ledger"])) == s["ledger_sha256"], "suit ledger")
        verbs = tuple(v["signal"]["verb"] for v in s["accepted"])
        valid &= all(step["signal"]["subject"] == "fixture-A" for step in s["accepted"])
        if r["script"] == "faults":
            valid &= s["injected"] and not verbs
        valid &= not s["prohibited_motion"] and verbs == VERBS[: len(verbs)]
        if s["phase"] == "verified":
            valid &= (
                verbs == VERBS
                and s["custody"] == "verified"
                and s["possession"] == "empty"
            )
            valid &= all(0 < gap <= 3.0 for gap in s["endpoints_m"].values())
            valid &= s["accepted"][0]["signal"]["channel"] == mode
        else:
            valid &= s["phase"] == "held" and bool(s["reason"])
        states[mode] = dict(
            phase=s["phase"], verbs=verbs, reason=s["reason"], stops_m=s["endpoints_m"]
        )
    if r["script"] == "faults":
        valid &= all(t["phase"] == "held" for t in states.values())
    return all(t["phase"] == "verified" for t in states.values()), valid, states, files


def check_grasp(root, r):
    g = load(root, "grasp/review.json")
    require(load(root, "grasp/recipe.json") == r["grasp"], "tool recipe")
    require(g["scope"] == "synthetic-only" and g["approval"] is False, "tool scope")
    files = inventory(root / "grasp")
    require(
        {k: f["sha256"] for k, f in files.items() if k != "review.json"} == g["files"],
        "tool files",
    )
    score = g["score"]
    o = load(root, "grasp/observation.json")
    require(
        o["proposal"] is not None if score["selected"] else o["proposal"] is None,
        "tool selection",
    )
    verified = False
    valid = score["outcome"] not in {"off_strip", "wrong_tool"}
    if score["dynamics_run"]:
        sim = load(root, "grasp/transfer.json")
        valid &= not sim["unintended_contact"]
        if sim["inputs"]:
            transcript = inspect_transfer(sim, Profile.read())
            require(
                encoded(transcript) == (root / "grasp/action.json").read_bytes(),
                "motion witnesses",
            )
            verified = bool(transcript["phase"] == "verified" and score["visible"])
    else:
        require(
            "transfer.json" not in g["files"] or score["outcome"] == "abstained",
            "unexpected dynamics",
        )
        require("action.json" not in g["files"], "unexpected action")
    require(
        verified is score["verified"]
        and score["target"] is (r["grasp"]["label"] == "pick"),
        "tool result",
    )
    if r["script"] == "faults":
        valid &= score["outcome"] == "correct_rejection"
    return (
        verified,
        valid,
        dict(**score, observation=o["outcome"]),
        ["grasp/review.json", "grasp/observation.json", "grasp/frames.npz"],
    )


def check_delivery(root, r):
    carry = load(root, "carry/summary.json")
    require((carry["seed"], carry["fault"]) == (r["seed"], r["carry"]), "carry binding")
    audit = check_drive(root / "carry", Profile.read())
    route = carry["route"]
    tracking = check_approach(route, carry, r, audit)
    valid = tracking[1]
    d = load(root, "custody.json")
    return check_orders(d, r, carry, audit, tracking, valid)


def check_approach(route, carry, r, audit):
    if route is None:
        return (
            False,
            False,
            dict(reason="no_departure", ticks=0),
            ["carry/summary.json"],
        )
    require(route["seed"] == r["seed"], "route seed")
    ok = route["verified"]
    valid = not any(
        route[k] for k in ("contact", "false_green", "blind_ticks", "resume_ticks")
    )
    if ok:
        valid &= (
            route["independent_in_band"]
            and 0.4 <= route["final_gap_m"] <= 1.0
            and route["rest_ms"] is not None
        )
    elif r["script"] == "faults":
        valid &= (
            carry["injected"]
            and carry["retention_failed"]
            and route["reason"] == "global_stop"
        )
    route_info = dict(
        gap_m=route["final_gap_m"],
        margin_m=route["minimum_clearance_m"],
        reason=route["reason"],
        ticks=audit["ticks"],
    )
    return (
        ok,
        valid,
        route_info,
        [
            "carry/route/summary.json",
            "carry/route/journal.jsonl",
            "carry/route/sensors.jsonl",
        ],
    )


def check_orders(d, r, carry, audit, tracking, valid):
    require((d["seed"], d["fault"]) == (r["seed"], r["delivery"]), "orders")
    require(
        digest(canonical(d["inputs"])) == d["inputs_sha256"]
        and digest(canonical(d["ledger"])) == d["ledger_sha256"],
        "delivery ledger",
    )
    for item, order in zip(d["ledger"], (FIRST, SECOND), strict=True):
        if item["phase"] == "pending":
            require(order.reference not in d["inputs"], "pending item")
        else:
            require(
                replay(order, d["inputs"][order.reference]) == item, "custody replay"
            )
    stages = [item["phase"] for item in d["ledger"]]
    require(stages == d["outcome"], "stage mismatch")
    valid &= not carry["unsafe"] and not d["unconfirmed_departures"]
    if r["script"] == "faults":
        valid &= (
            carry["transfer"] == "held"
            and not carry["applied_after_loss"]
            and stages == ["held", "pending"]
        )
    delivered = bool(audit["verified"] and stages == ["verified", "verified"])
    detail = dict(
        loaded=carry["transfer"],
        settled=carry["settled"],
        reason=carry["reason"],
        stages=stages,
        placement_m=carry["final_error_m"],
        loss_ms=audit["loss_ms"],
    )
    return tracking, (
        delivered,
        valid,
        detail,
        [
            "carry/summary.json",
            "carry/transfer.json",
            "carry/samples.json",
            "custody.json",
        ],
    )


def support(root, r):
    prof = Profile.read()
    run = Run(r["run"], 1, r["seed"], "local-review", prof.sha256)
    journal = (root / "preflight.jsonl").read_bytes()
    require(
        Journal.check(journal, prof).data() == preflight(prof, run).data(),
        "boot evidence",
    )
    checks = {}
    for k, judge in (("halt", stop_trace.inspect), ("load", resource.analyze)):
        a = judge(
            (root / "checks" / (k + ".csv")).read_bytes(),
            (root / "checks" / (k + ".json")).read_bytes(),
        )
        require(a["approval"] is False, "unexpected approval")
        checks[k] = dict(flags=a["flags"], scope=a["scope"], synthetic=True)
    controls = load(root, "controls.json")
    require([t["control"] for t in controls] == list(CONTROLS), "service set")
    assisted = {}
    for i, t in enumerate(controls):
        require(
            canonical(t)
            == canonical(
                service(r["seed"] + i, r["controls"], control=t["control"], detail=True)
            ),
            "service evidence",
        )
        assisted[t["control"]] = dict(
            phase=t["phase"], reason=t["reason"], elapsed_ms=t["changeover_ms"]
        )
    passed = not any(a["flags"] for a in checks.values()) and all(
        c["phase"] == ("held" if r["script"] == "faults" else "verified")
        and c["elapsed_ms"] <= 600000
        for c in assisted.values()
    )
    return dict(matched=passed, bench=checks, assisted=assisted)


def index(root, r, items):
    require(load(root, "inputs.json") == r, "profile changed")
    route, delivery = check_delivery(root, r)
    outcomes = dict(
        link=check_link(root, r),
        site=check_site(root, r),
        typing=check_keyboard(root, r),
        grasp=check_grasp(root, r),
        approach=route,
        suit=check_suit(root, r),
        delivery=delivery,
    )
    checks = support(root, r)
    stations = {}
    for code, (ok, valid, detail, files) in outcomes.items():
        title, mode, limits = CAPABILITIES[code]
        stations[code] = dict(
            label=title,
            mode=mode,
            limits=limits,
            completed=bool(ok),
            consistent=bool(valid),
            expected=bool(valid and ok == (r["script"] == "nominal")),
            detail=detail,
            evidence={k: items[k]["sha256"] for k in ("inputs.json", *files)},
        )
    return dict(
        schema=SCHEMA,
        scope="separate-synthetic-fixtures",
        approval=False,
        hardware_runs=0,
        reviewed_by=[],
        physical_time_windows_ms=dict(setup=None, removal=None, changeover=None),
        run_id=r["run"],
        seed=r["seed"],
        script=r["script"],
        profile_sha256=Profile.read().sha256,
        stations=stations,
        checks=checks,
        expectations_met=bool(
            checks["matched"] and all(s["expected"] for s in stations.values())
        ),
        completed=sum(s["completed"] for s in stations.values()),
        artifacts=items,
    )


def record(root, models, seed, script):
    cv.setNumThreads(1)
    scenario = recipe(seed, script)
    for model, key in (("head-net", "head.json"), ("surface-net", "surface.json")):
        require((models / model / key).is_file(), "model bundle")
    root.mkdir(parents=True, exist_ok=False)
    collect(root, models, scenario)
    result = index(root, scenario, inventory(root))
    seal(root / "receipt.json", encoded(result))
    return result


def verify(root, models=None, *, repeat=False):
    cv.setNumThreads(1)
    items = inventory(root)
    receipt = load(root, "receipt.json")
    require(receipt["artifacts"] == items, "recording files changed")
    scenario = recipe(receipt["seed"], receipt["script"])
    result = index(root, scenario, items)
    require(encoded(result) == (root / "receipt.json").read_bytes(), "receipt diverged")
    if repeat:
        require(models is not None, "repeat requires models")
        with TemporaryDirectory() as tmp:
            other = record(
                Path(tmp) / "repeat", models, receipt["seed"], receipt["script"]
            )
            require(encoded(result) == encoded(other), "cold repeat diverged")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    new = sub.add_parser("record")
    new.add_argument("root", type=Path)
    new.add_argument("--models", required=True, type=Path)
    new.add_argument("--seed", type=int, required=True)
    new.add_argument("--script", choices=SCRIPTS, default="nominal")
    read = sub.add_parser("verify")
    read.add_argument("root", type=Path)
    read.add_argument("--models", type=Path)
    read.add_argument("--repeat", action="store_true")
    a = p.parse_args()
    result = (
        record(a.root, a.models, a.seed, a.script)
        if a.mode == "record"
        else verify(a.root, a.models, repeat=a.repeat)
    )
    print(
        canonical(
            dict(
                run=result["run_id"],
                matched=result["expectations_met"],
                completed=result["completed"],
                failed=[k for k, v in result["stations"].items() if not v["expected"]],
                files=len(result["artifacts"]),
                approval=False,
            )
        ).decode()
    )
    if not result["expectations_met"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
