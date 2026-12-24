"""Site archive operations. No sensor acquisition or device interface."""

from pathlib import Path
from ..records import canonical, digest, parse, seal


def configure(parent):
    group = parent.add_parser("site", help="archive inert terrain reference records")
    commands = group.add_subparsers(dest="operation", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("folder", type=Path)
    demo.add_argument("--seed", type=int, default=789)
    demo.add_argument(
        "--calibrated",
        action="store_true",
        help="include recorded counts and reference checks",
    )
    pack = commands.add_parser(
        "ambient", help="combine two inert logger originals into a visit attachment"
    )
    pack.add_argument("reference", type=Path)
    pack.add_argument("acquisition", type=Path)
    pack.add_argument("output", type=Path)
    extract = commands.add_parser(
        "unpack", help="recover an ambient calibration and trace losslessly"
    )
    extract.add_argument("packet", type=Path)
    extract.add_argument("folder", type=Path)
    ingest = commands.add_parser("import")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("source", type=Path)
    check = commands.add_parser("check")
    check.add_argument("folder", type=Path)
    check.add_argument("run")
    check.add_argument("visits", nargs="+")
    check.add_argument("--revision", type=int, default=1)
    check.add_argument("--report", type=Path)
    check.add_argument(
        "--calibrated", action="store_true", help="require recomputed ambient values"
    )


def run(args):
    from .archive import prepare, publish, read, _read, _name
    from . import ambient
    from .fixture import visit
    from .report import html

    if args.operation == "ambient":
        name = _name(args.output.name)
        data = ambient.package(_read(args.reference), _read(args.acquisition))
        source = parse(ambient.unpack(parse(data))[1])
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("samples"), list)
            or not source["samples"]
        ):
            raise ValueError("empty logger capture")
        sample = source["samples"][-1]
        cap = {k: source[k] for k in ambient.VISIT}
        cap.update(
            ms=sample["ms"],
            role="ambient",
            heading_deg=None,
            reference_deg=None,
            file=name,
            sha256=digest(data),
        )
        evidence = ambient.evaluate(parse(data), cap)
        seal(args.output, data)
        print(canonical(dict(capture=cap, flags=evidence["flags"])).decode())
        return 2 if evidence["flags"] else 0
    if args.operation == "unpack":
        ref, raw = ambient.unpack(parse(_read(args.packet)))
        seal(args.folder / "reference.json", ref)
        seal(args.folder / "acquisition.json", raw)
        return 0

    root = args.folder
    if args.operation == "demo":
        out = root / "archive"
        records = []
        for i in (1, 2):
            source = root / "sources" / f"station-{i}"
            from .ambient_fixture import packet

            info = visit(
                source,
                args.seed,
                i,
                ambient_packet=packet(args.seed, i) if args.calibrated else None,
            )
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

    def result(record):
        m = record.manifest
        flags = list(m["flags"])
        profiled = "instrument" in m["quality"].get("ambient", {})
        if getattr(args, "calibrated", False) and not profiled:
            flags.append("ambient.calibration_unavailable")
        return dict(
            run=m["run"],
            site=m["site"],
            complete=not flags,
            flags=flags,
            sha256=record.fingerprint,
        )

    rows = [result(r) for r in records]
    print(canonical(rows).decode())
    return 0 if all(row["complete"] for row in rows) else 2
