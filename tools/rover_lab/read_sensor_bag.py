"""Inspect a trusted local ROS 2 recording or extract a sealed stereo replay. No playback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rosbags.rosbag2 import ReaderError
from rosbags.serde import SerdeError

from sensor_bag import scan, publish


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "topics", help="List supported connections without reading image data"
    ).add_argument("bag", type=Path)
    for k, help_text in (
        ("audit", "Save a timing and pairing report, even if a join fails"),
        ("extract", "Write a new replay directory after complete validation"),
    ):
        c = sub.add_parser(k, help=help_text)
        c.add_argument("bag", type=Path)
        c.add_argument("profile", type=Path)
        c.add_argument("out", type=Path)
        c.add_argument(
            "--rates", type=Path, help="Require a matched drive and IMU recording"
        )
        c.add_argument(
            "--verify",
            action="store_true",
            help="Recompute and compare with an existing result",
        )
    a = p.parse_args(argv)
    try:
        if a.command == "topics":
            print(json.dumps(scan.catalog(a.bag), indent=2))
            return 0
        if a.command == "audit":
            _, selection, _ = publish.prepare(a.bag, a.profile, a.rates)
            publish.write_report(a.bag, a.out, selection, verify=a.verify)
            output = publish.report(selection)
        else:
            output = publish.extract(a.bag, a.profile, a.out, a.rates, verify=a.verify)
        summary = dict(
            source=output["selected_sha256"],
            channels=output["channels"],
            stereo_pairs=output["pairing"]["accepted"],
            unused=output["pairing"]["unused"],
            errors=output["errors"],
        )
        if a.rates:
            summary.update(
                gyro=output["imu"]["counts"],
                motion=output["motion"]["counts"],
                optical_intervals=output["motion"]["optical_intervals"],
            )
        print(json.dumps(summary, indent=2))
        return 2 if output["errors"] else 0
    except (
        OSError,
        ReaderError,
        SerdeError,
        TypeError,
        KeyError,
        ValueError,
        OverflowError,
    ) as e:
        print(f"Cannot {a.command} recording. {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
