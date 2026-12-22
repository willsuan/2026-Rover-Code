"""Generate read-only trace examples and check captured fixture data."""

import csv
from pathlib import Path
from ..records import canonical, seal


def configure(parent):
    p = parent.add_parser("bench", help="measure recorded load or stopping behavior")
    p.add_argument("kind", choices=("load", "halt"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fixture", type=Path, help="generate a CSV and JSON pair here"
    )
    source.add_argument("--csv", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--fault", default="none")
    p.add_argument("--output", type=Path)


def run(args):
    if args.kind == "load":
        from .resource import fixture, analyze
    else:
        from .stop_trace import fixture, inspect as analyze
    if args.fixture:
        if args.config:
            raise ValueError("generated examples provide their own profile")
        data, profile = fixture(args.fault)
        seal(args.fixture / "measurement.csv", data)
        seal(args.fixture / "profile.json", profile)
    else:
        if not args.config or args.fault != "none":
            raise ValueError("recordings need --config and cannot take --fault")
        data = args.csv.read_bytes()
        profile = args.config.read_bytes()
    try:
        info = analyze(data, profile)
    except csv.Error as e:
        raise ValueError("trace_format") from e
    if args.output:
        seal(args.output, canonical(info) + b"\n")
    print(canonical(info).decode())
    return 2 if info["flags"] else 0
