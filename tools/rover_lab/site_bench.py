"""Repeat two-site exports, including interruptions before each commit step."""

import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

from rover_replay.site.archive import prepare, publish, read, _plan
from rover_replay.site.fixture import visit
from rover_replay.site.report import html
from rover_replay.records import canonical, seal, digest


def one(root, seed, index):
    out = root / "archive"
    records = []
    attempts = []
    for site in (1, 2):
        source = root / f"source{site}"
        meta = visit(source, seed, site)
        r = prepare(source)
        count = len(list(_plan(out, r)))
        stops = (
            range(count)
            if index == 0 and site == 1
            else [(seed * 7 + index + site) % count]
        )
        for k in stops:
            try:
                publish(out, r, interrupt_after=k)
            except InterruptedError:
                attempts.append(k)
            else:
                raise ValueError("missing_interruption")
            try:
                read(out, meta["run"], meta["site"])
            except FileNotFoundError:
                pass
            else:
                raise ValueError("partial_commit")
        if not publish(out, r) or publish(out, r):
            raise ValueError("duplicate_commit")
        records.append(read(out, meta["run"], meta["site"]))
        if not r.manifest["complete"] or records[-1].fingerprint != r.fingerprint:
            raise ValueError("archive_restore")
    if records[0].manifest["subject"] == records[1].manifest["subject"]:
        raise ValueError("duplicate_subject")
    a, b = ({c["sha256"] for c in r.manifest["captures"].values()} for r in records)
    if a & b or len(list(out.rglob("manifest.json"))) != 2:
        raise ValueError("cross_site_or_duplicate")
    return dict(
        seed=seed,
        sites=[r.fingerprint for r in records],
        interruptions=attempts,
        report_sha256=digest(html(records)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=6123)
    args = p.parse_args()
    rows = []
    for i in range(10):
        with TemporaryDirectory() as temp:
            rows.append(one(Path(temp), args.seed + i, i))
    summary = dict(
        scope="synthetic-inert-reference",
        verified_runs=len(rows),
        visits=2 * len(rows),
        interrupted_writes=sum(len(r["interruptions"]) for r in rows),
        rows=rows,
    )
    seal(args.output, canonical(summary) + b"\n")
    print(canonical({k: v for k, v in summary.items() if k != "rows"}).decode())


if __name__ == "__main__":
    main()
