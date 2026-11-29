"""Command line entry point: ``benchx <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _cmd_import(args: argparse.Namespace) -> int:
    from benchx.scrub import find_leaks, scrub_users

    if args.source == "llmbench":
        from benchx.importers.llmbench import IMPORTER, import_llmbench

        writer, report = import_llmbench(args.src, args.study)
    else:
        from benchx.importers.dlt import IMPORTER, import_dlt

        writer, report = import_dlt(args.src, args.study)
    counts = writer.write(
        args.results,
        provenance={
            "importer": IMPORTER,
            "source": args.source,
            "skipped": [{"path": p, "reason": r} for p, r in report.skipped],
        },
    )
    print(json.dumps({"study": args.study, "counts": counts, "skipped": len(report.skipped)}))
    leaks = find_leaks(args.results / args.study, scrub_users())
    if leaks:
        print(f"personal data left in: {leaks}", file=sys.stderr)
        return 1
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    from benchx.build import build

    manifest = build(args.results, args.out)
    print(json.dumps({"version": manifest["version"], "counts": manifest["counts"]}))
    return 0


def _cmd_schema(args: argparse.Namespace) -> int:
    from benchx.schemagen import write

    stale = write(args.out, check=args.check)
    if stale and args.check:
        print(f"schema files out of date: {stale}; run `benchx schema`", file=sys.stderr)
        return 1
    print("schema up to date" if not stale else f"wrote {stale}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from benchx.checks import check_results

    problems = check_results(args.results)
    for p in problems:
        print(p, file=sys.stderr)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchx", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    imp = sub.add_parser("import", help="import another tool's results into results/")
    imp.add_argument("source", choices=["llmbench", "dlt"])
    imp.add_argument("src", type=Path, help="source results directory")
    imp.add_argument("--study", required=True)
    imp.add_argument("--results", type=Path, default=ROOT / "results")
    imp.set_defaults(fn=_cmd_import)

    b = sub.add_parser("build", help="build the browser dataset from results/")
    b.add_argument("--results", type=Path, default=ROOT / "results")
    b.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "data")
    b.set_defaults(fn=_cmd_build)

    s = sub.add_parser("schema", help="export JSON Schema for the data contracts")
    s.add_argument("--out", type=Path, default=ROOT / "schema")
    s.add_argument("--check", action="store_true", help="fail if the files are out of date")
    s.set_defaults(fn=_cmd_schema)

    c = sub.add_parser("check", help="validate results/: contracts, consistency, personal data")
    c.add_argument("--results", type=Path, default=ROOT / "results")
    c.set_defaults(fn=_cmd_check)

    args = p.parse_args(argv)
    return int(args.fn(args))
