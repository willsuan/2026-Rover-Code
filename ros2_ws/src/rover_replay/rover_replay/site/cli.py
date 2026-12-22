"""Site archive operations. No sensor acquisition or device interface."""

from pathlib import Path
from ..records import canonical, seal


def configure(parent):
    group = parent.add_parser("site", help="archive inert terrain reference records")
    commands = group.add_subparsers(dest="operation", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("folder", type=Path)
    demo.add_argument("--seed", type=int, default=789)
    ingest = commands.add_parser("import")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("source", type=Path)
    check = commands.add_parser("check")
    check.add_argument("folder", type=Path)
    check.add_argument("run")
    check.add_argument("visits", nargs="+")
    check.add_argument("--revision", type=int, default=1)
    check.add_argument("--report", type=Path)


def run(args):
    from .archive import prepare, publish, read
    from .fixture import visit
    from .report import html

    root = args.folder
    if args.operation == "demo":
        out = root / "archive"
        records = []
        for i in (1, 2):
            source = root / "sources" / f"station-{i}"
            info = visit(source, args.seed, i)
            rec = prepare(source)
            try:
                publish(out, rec, interrupt_after=11 + i * 4)
            except InterruptedError:
                pass
            publish(out, rec)
            if publish(out, rec):
                raise ValueError("duplicate_commit")
            records.append(read(out, info["run"], info["site"]))
        seal(root / "index.html", html(records))
    elif args.operation == "import":
        rec = prepare(args.source)
        publish(root, rec)
        m = rec.manifest
        records = [read(root, m["run"], m["site"], m["revision"])]
    else:
        records = [read(root, args.run, site, args.revision) for site in args.visits]
        if args.report:
            seal(args.report, html(records))
    print(
        canonical(
            [
                dict(
                    run=r.manifest["run"],
                    site=r.manifest["site"],
                    complete=r.manifest["complete"],
                    flags=r.manifest["flags"],
                    sha256=r.fingerprint,
                )
                for r in records
            ]
        ).decode()
    )
    return 0 if all(r.manifest["complete"] for r in records) else 2
