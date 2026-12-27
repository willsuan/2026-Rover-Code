"""Print a compact reference to one checked, immutable landscape visit."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


SCHEMA = "rover-site-receipt-v1"
MAX_SAFE_INTEGER = 2**53 - 1  # JSON numbers must survive a browser round trip.


def receipt(root: Path, run: str, site: str, revision: int) -> dict:
    """Read the requested revision only. Keep all recorded site warnings."""
    from rover_replay.records import identifier, natural
    from rover_replay.site.archive import read

    natural(revision, 1, MAX_SAFE_INTEGER)
    record = read(root, run, site, revision)
    manifest = record.manifest
    flags = manifest["flags"]
    if not isinstance(flags, list) or manifest["complete"] is not (not flags):
        raise ValueError("inconsistent site status")
    return {
        "schema": SCHEMA,
        "run": manifest["run"],
        "site": manifest["site"],
        "revision": natural(manifest["revision"], 1, MAX_SAFE_INTEGER),
        "epoch": natural(manifest["epoch"], 1, MAX_SAFE_INTEGER),
        "subject": manifest["subject"],
        "fingerprint": record.fingerprint,
        "flags": [identifier(flag) for flag in flags],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path, help="landscape-v1 archive root")
    parser.add_argument("run")
    parser.add_argument("site")
    parser.add_argument("--revision", required=True, action="append")
    args = parser.parse_args(argv)
    if len(args.revision) != 1 or not re.fullmatch(r"[1-9][0-9]{0,15}", args.revision[0]):
        parser.error("specify exactly one positive decimal revision")
    try:
        from rover_replay.records import canonical

        result = receipt(args.archive, args.run, args.site, int(args.revision[0]))
    except ImportError:
        parser.error("use the offline replay environment described in RECEIPT.md")
    except FileNotFoundError:
        parser.exit(1, "Missing visit, claim or attachment. Check the exact revision.\n")
    except (OSError, ValueError, TypeError, LookupError, AttributeError, OverflowError):
        parser.exit(1, "Cannot verify this visit or represent it as a browser receipt.\n")
    print(canonical(result).decode("ascii"))
    return 0


if __name__ == "__main__":
    # Prefer the checked-out reader over any installed ROS workspace.
    src = Path(__file__).resolve().parents[2] / "ros2_ws" / "src"
    sys.path[:0] = [str(src / name) for name in ("rover_replay", "perception")]
    raise SystemExit(main())
