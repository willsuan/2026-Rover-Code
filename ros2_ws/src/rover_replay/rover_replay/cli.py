"""Offline experiments only. All run time is virtual unless marked as wall time."""

import argparse
from pathlib import Path

from .clock import Stamp
from .executive import Executive, Proof
from .records import Journal, Profile, Run, canonical, digest, seal


def preflight(profile: Profile, run: Run) -> Journal:
    j = Journal(run)
    e = Executive(j)
    gen = e.start(0, "probe", "post", 500, origin="fixture")
    e.cancel(profile.period_ms, "probe")
    e.acknowledge(
        2 * profile.period_ms,
        "probe",
        Proof(
            "probe",
            gen,
            Stamp(run.epoch, 2 * profile.period_ms),
            "rest",
            "virtual-rest-1",
            True,
        ),
    )
    return j


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, help="strict offline profile JSON")
    cmd = parser.add_subparsers(dest="action", required=True)
    boot = cmd.add_parser(
        "preflight", help="test cancellation and deterministic replay"
    )
    boot.add_argument("--owner", default="local-review")
    boot.add_argument("--output", type=Path)
    verify = cmd.add_parser("verify", help="check journal, sequence and profile")
    verify.add_argument("journal", type=Path)
    drive = cmd.add_parser(
        "fit-drive", help="fit drive lag and geometry from a synchronized trace"
    )
    input_group = drive.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--csv", type=Path)
    input_group.add_argument(
        "--fixture", type=Path, help="write and fit a generated trace"
    )
    loc = cmd.add_parser(
        "fusion", help="compare delayed-fix strategies on the same observations"
    )
    loc.add_argument("--seed", type=int, default=721)
    terrain = cmd.add_parser(
        "terrain", help="compare costs on three study elevation crops"
    )
    terrain.add_argument("source", type=Path)
    terrain.add_argument("--output", type=Path)
    prism = cmd.add_parser(
        "prism", help="score single-board and three-face post estimators"
    )
    prism.add_argument("--seed", type=int, default=95331)
    prism.add_argument("--scenes", type=int, default=100)
    prism.add_argument("--output", type=Path)
    route = cmd.add_parser("route", help="run a disconnected closed-loop approach")
    route.add_argument("--seed", type=int, default=211)
    route.add_argument("--fault", default="none")
    route.add_argument("--owner", default="local-review")
    route.add_argument(
        "--supervision", default="off", help="disconnected C2 and local health fixture"
    )
    route.add_argument("--detour-weight", type=float, default=10.0)
    route.add_argument("--output", type=Path)
    route.add_argument(
        "--layout", default="none", help="unmapped virtual obstacle fixture"
    )
    route.add_argument(
        "--mapping",
        action="store_true",
        help="use scan updates and replanning during staging",
    )
    route.add_argument(
        "--record", action="store_true", help="include lossless sensor inputs"
    )
    recall = cmd.add_parser(
        "recall", help="stop and retrace a recorded outbound centerline in simulation"
    )
    recall.add_argument("--seed", type=int, default=211)
    recall.add_argument("--layout", default="none")
    recall.add_argument("--at-ms", type=int, default=14000)
    recall.add_argument(
        "--metres", type=float, help="partial return in metres, default to start"
    )
    recall.add_argument("--fault", default="none")
    recall.add_argument("--output", type=Path)
    recall.add_argument("--record", action="store_true")
    replay = cmd.add_parser(
        "play", help="replay recorded sensors and check every decision"
    )
    replay.add_argument("tape", type=Path)
    replay.add_argument("--journal", type=Path)
    arm = cmd.add_parser(
        "fit-arm", help="estimate link lengths and joint offsets from a tip survey"
    )
    arm_input = arm.add_mutually_exclusive_group(required=True)
    arm_input.add_argument("--csv", type=Path)
    arm_input.add_argument("--fixture", type=Path)
    keys = cmd.add_parser(
        "keyboard", help="type a practice code in a disconnected contact model"
    )
    keys.add_argument("code")
    keys.add_argument("--seed", type=int, default=311)
    keys.add_argument("--fault", default="none")
    keys.add_argument("--output", type=Path, help="save a detailed trace")
    delivery = cmd.add_parser(
        "delivery", help="replay staged delivery against a custody ledger"
    )
    delivery.add_argument("--seed", type=int, default=630)
    delivery.add_argument("--fault", default="none")
    delivery.add_argument(
        "--output", type=Path, help="save detailed observations and evaluation"
    )
    pickup = cmd.add_parser(
        "pickup", help="exercise a five-axis virtual arm and free handle"
    )
    pickup.add_argument("--seed", type=int, default=362)
    pickup.add_argument("--fault", default="none")
    pickup.add_argument(
        "--effort-n", type=float, help="optional simulated slide servo effort target"
    )
    pickup.add_argument(
        "--output", type=Path, help="save detailed observations and evaluation"
    )
    suit = cmd.add_parser(
        "suit", help="rehearse ordered suit events against a virtual surrogate"
    )
    suit.add_argument("--seed", type=int, default=571)
    suit.add_argument("--fault", default="none")
    suit.add_argument("--channel", choices=("device", "sign"), default="device")
    suit.add_argument(
        "--output", type=Path, help="save detailed observations and evaluation"
    )
    service = cmd.add_parser(
        "service", help="check a disconnected assisted control sequence"
    )
    service.add_argument("--seed", type=int, default=334)
    service.add_argument("--fault", default="none")
    service.add_argument("--control", default="button")
    service.add_argument(
        "--output", type=Path, help="save detailed observations and evaluation"
    )
    from .site.cli import configure, run as site

    from .bench.cli import configure as configure_bench, run as bench

    configure_bench(cmd)
    configure(cmd)
    link = cmd.add_parser("link", help="compare offline serial budgets and expiry")
    link.add_argument("--seed", type=int, default=813)
    link.add_argument("--fault", default="none")
    link.add_argument(
        "--output", type=Path, help="save detailed observations and evaluation"
    )
    exchange = cmd.add_parser(
        "exchange", help="write and read back an offline ROS 2 audit bag"
    )
    exchange.add_argument("tape", type=Path)
    exchange.add_argument(
        "--interfaces",
        type=Path,
        help="directory containing the reviewed rover_interfaces .msg files",
    )
    exchange.add_argument("--storage", choices=("sqlite3", "mcap"), default="sqlite3")
    exchange.add_argument("--output", required=True, type=Path)
    readback = cmd.add_parser(
        "check-exchange",
        help="verify a SQLite bag with installed ROS message types, without a graph",
    )
    readback.add_argument("folder", type=Path)
    nav = cmd.add_parser(
        "nav-check",
        help="exercise ROS navigation types in memory without discovery or hardware",
    )
    nav.add_argument("--starts", type=int, default=20)
    nav.add_argument("--output", type=Path)
    instrument = cmd.add_parser(
        "inspect-site", help="check a committed visit against its source telemetry"
    )
    instrument.add_argument("archive", type=Path)
    instrument.add_argument("run")
    instrument.add_argument("site")
    instrument.add_argument("--revision", type=int, default=1)
    instrument.add_argument(
        "--native", action="store_true", help="check installed ROS message codec"
    )
    instrument.add_argument("--output", type=Path)
    handling = cmd.add_parser(
        "inspect-pickup",
        help="verify a fixed-base transfer against the custody log and post-hold samples",
    )
    handling.add_argument("capture", type=Path)
    handling.add_argument(
        "--native", action="store_true", help="check installed ROS action codec"
    )
    handling.add_argument("--output", type=Path)
    carry = cmd.add_parser(
        "carry", help="couple virtual load feedback to a GNSS and camera approach"
    )
    carry.add_argument("--seed", type=int, default=211)
    carry.add_argument("--fault", default="none")
    carry.add_argument(
        "--fixed-height",
        action="store_true",
        help="use the nominal wrist height for comparison",
    )
    carry.add_argument(
        "--direct-descent",
        action="store_true",
        help="omit the last slow segment for comparison",
    )
    carry.add_argument(
        "--output", type=Path, help="record the payload, telemetry and sensor tape"
    )
    carry_check = cmd.add_parser(
        "check-carry", help="audit jointly recorded route and load feedback"
    )
    carry_check.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        profile = Profile.read(args.profile.read_bytes() if args.profile else None)
        if args.action == "inspect-site":
            from .instrument_exchange import inspect

            result = inspect(
                args.archive, args.run, args.site, args.revision, cdr=args.native
            )
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(canonical(result).decode())
            return 0
        if args.action == "inspect-pickup":
            from .manip_exchange import inspect
            from .records import parse

            if (
                args.capture.is_symlink()
                or not args.capture.is_file()
                or args.capture.stat().st_size > 32_000_000
            ):
                raise ValueError("capture file")
            result = inspect(parse(args.capture.read_bytes()), profile, cdr=args.native)
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {k: v for k, v in result.items() if k not in ("journal", "action")}
                ).decode()
            )
            return 0
        if args.action == "nav-check":
            from .nav_exercise import rehearse

            result = rehearse(args.starts)
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(canonical({k: v for k, v in result.items() if k != "cases"}).decode())
            return 0
        if args.action == "check-exchange":
            from .native_exchange import native_check

            print(canonical(native_check(args.folder, profile)).decode())
            return 0
        if args.action == "exchange":
            from .exchange import export

            print(
                canonical(
                    export(
                        args.tape,
                        args.output,
                        profile,
                        interfaces=args.interfaces,
                        storage=args.storage,
                    )
                ).decode()
            )
            return 0
        if args.action == "keyboard":
            from .manip.key_trial import run as type_code

            data = type_code(
                args.code, args.seed, fault=args.fault, trace=bool(args.output)
            )
            if args.output:
                seal(args.output, canonical(data) + b"\n")
                del data["tip_trace_ms_xyz_travel"], data["key_centers"]
            print(canonical(data).decode())
            return 0
        if args.action == "delivery":
            from .delivery_trial import trial as delivery_trial

            result = delivery_trial(args.seed, args.fault, detail=bool(args.output))
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "inputs",
                            "ledger",
                            "trace",
                            "hold",
                            "survey_csv",
                            "jaw_feedback",
                        )
                    }
                ).decode()
            )
            return 0
        if args.action == "pickup":
            from .manip.pick_trial import trial as pickup_trial

            result = pickup_trial(
                args.seed, args.fault, detail=bool(args.output), effort_n=args.effort_n
            )
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "inputs",
                            "ledger",
                            "trace",
                            "hold",
                            "survey_csv",
                            "jaw_feedback",
                        )
                    }
                ).decode()
            )
            return 0
        if args.action == "suit":
            from .suit_trial import trial as suit_trial

            result = suit_trial(
                args.seed, args.fault, detail=bool(args.output), channel=args.channel
            )
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "inputs",
                            "ledger",
                            "trace",
                            "hold",
                            "survey_csv",
                            "jaw_feedback",
                        )
                    }
                ).decode()
            )
            return 0
        if args.action == "service":
            from .service_trial import trial as service_trial

            result = service_trial(
                args.seed, args.fault, detail=bool(args.output), control=args.control
            )
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "inputs",
                            "ledger",
                            "trace",
                            "hold",
                            "survey_csv",
                            "jaw_feedback",
                        )
                    }
                ).decode()
            )
            return 0
        if args.action == "bench":
            return bench(args)
        if args.action == "site":
            return site(args)
        if args.action == "link":
            from .link import compare as link_trial

            result = link_trial(args.seed, args.fault, detail=bool(args.output))
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            print(
                canonical(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "inputs",
                            "ledger",
                            "trace",
                            "hold",
                            "survey_csv",
                            "jaw_feedback",
                        )
                    }
                ).decode()
            )
            return 0
        if args.action == "check-carry":
            from .mobile_check import verify as verify_mobile

            print(canonical(verify_mobile(args.folder, profile)).decode())
            return 0
        if args.action == "carry":
            from .mobile import trial as mobile_trial

            result = mobile_trial(
                args.seed,
                args.fault,
                profile=profile,
                folder=args.output,
                adapt=not args.fixed_height,
                gentle=not args.direct_descent,
            )
            print(canonical(result).decode())
            return 0
        if args.action == "route":
            from .route_trial import run_route
            from .tape import Tape, export_route

            if args.record and not args.output:
                parser.error("--record requires --output")
            tape = Tape() if args.record else None
            result = run_route(
                args.seed,
                args.fault,
                profile=profile,
                owner=args.owner,
                capture=tape,
                layout=args.layout,
                mapping=args.mapping,
                detour_weight=args.detour_weight,
                supervision=args.supervision,
            )
            if args.output:
                export_route(args.output, result, tape)
            print(canonical(result.summary).decode())
            return 0
        if args.action == "recall":
            from .recall_trial import run_recall
            from .tape import Tape, export_route

            if args.record and not args.output:
                parser.error("--record requires --output")
            tape = Tape() if args.record else None
            result = run_recall(
                args.seed,
                layout=args.layout,
                at_ms=args.at_ms,
                metres=args.metres,
                fault=args.fault,
                capture=tape,
                profile=profile,
            )
            if args.output:
                export_route(args.output, result, tape)
            print(canonical(result.summary).decode())
            return 0
        if args.action == "play":
            from .tape import play

            data = play(args.tape.read_bytes(), profile)
            if args.journal:
                seal(args.journal, data)
            print(canonical(dict(replayed=True, journal_sha256=digest(data))).decode())
            return 0
        if args.action == "prism":
            from .prism_trial import prism_trial

            result = prism_trial(args.seed, args.scenes)
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            del result["rows"]
            print(canonical(result).decode())
            return 0
        if args.action == "terrain":
            from .terrain_trial import terrain_trial

            result = terrain_trial(args.source)
            if args.output:
                seal(args.output, canonical(result) + b"\n")
            del result["routes"]
            print(canonical(result).decode())
            return 0
        if args.action == "fusion":
            from .fusion_trial import fusion_trial

            print(canonical(fusion_trial(args.seed)).decode())
            return 0
        if args.action == "fit-arm":
            from .manip.calibration import describe, fixture

            raw = fixture() if args.fixture else args.csv.read_bytes()
            if args.fixture:
                seal(args.fixture, raw)
            print(
                canonical(
                    dict(
                        scope="generated" if args.fixture else "provided-trace",
                        **describe(raw),
                    )
                ).decode()
            )
            return 0
        if args.action == "fit-drive":
            from .identification import describe, fixture

            if args.fixture:
                raw = fixture()
                seal(args.fixture, raw)
            else:
                raw = args.csv.read_bytes()
            print(
                canonical(
                    dict(
                        scope="generated" if args.fixture else "provided-trace",
                        **describe(raw),
                    )
                ).decode()
            )
            return 0
        if args.action == "preflight":
            run = Run("preflight", 1, 0, args.owner, profile.sha256)
            raw = preflight(profile, run).data()
            if raw != preflight(profile, run).data():
                raise ValueError("replay divergence")
            if args.output:
                seal(args.output, raw)
        else:
            raw = args.journal.read_bytes()
        result = Journal.check(raw, profile)
        print(
            canonical(
                dict(scope="offline", run=result.run.run_id, sha256=digest(raw))
            ).decode()
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ImportError,
    ) as exc:
        parser.error(str(exc))
    return 0
