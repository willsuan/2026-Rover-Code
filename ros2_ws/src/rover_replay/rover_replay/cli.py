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
    args = parser.parse_args(argv)
    try:
        profile = Profile.read(args.profile.read_bytes() if args.profile else None)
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
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    return 0
