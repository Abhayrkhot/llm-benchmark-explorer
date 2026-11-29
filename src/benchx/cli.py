"""Command line entry point: ``benchx <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _cmd_import(args: argparse.Namespace) -> int:
    from benchx.scrub import find_leaks, scrub_users

    if args.source == "llmbench":
        from benchx.importers.llmbench import IMPORTER, import_llmbench

        writer, report = import_llmbench(args.src, args.study)
    elif args.source == "campaign":
        from benchx.importers.campaign import IMPORTER, import_campaign

        writer, report = import_campaign(args.src, args.study)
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

    manifest = build(args.results, args.out, args.scenarios)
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


def _runs(args: argparse.Namespace) -> list[Any]:
    from benchx.scenario import load_scenario, resolve

    sc = load_scenario(args.scenario)
    variants = args.variants.split(",") if args.variants else list(sc.variants)
    repeats = [int(x) for x in args.repeats.split(",")]
    return [resolve(sc, v, k) for v in variants for k in repeats]


def _cmd_scenarios(args: argparse.Namespace) -> int:
    from benchx.scenario import load_all, resolve

    scenarios = load_all(args.dir)
    for sc in scenarios.values():
        for v in sc.variants:
            resolve(sc, v, 1)
        print(f"{sc.id:44s} {sc.engine.name:6s} {sc.hardware.gpu:10s} {', '.join(sc.variants)}")
    print(f"{len(scenarios)} scenarios valid")
    return 0


def _cmd_resolve(args: argparse.Namespace) -> int:
    from benchx.runner import engine_for, llmbench_argvs, wrap_command
    from benchx.site import load_site

    site = load_site(args.site)
    for run in _runs(args):
        cmd = wrap_command(engine_for(run, site).command(run, 8000), run, site)
        argv = llmbench_argvs(run, site, "http://127.0.0.1:8000", Path("OUT"), gpu_monitor=True)
        print(json.dumps({"tag": run.tag, "hash": run.hash, "engine": cmd, "llmbench": argv}))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from benchx.runner import execute, smoke
    from benchx.site import load_site

    site = load_site(args.site)
    failed = 0
    for run in _runs(args):
        r = smoke(run) if args.smoke else run
        d = execute(r, site, args.out, gpu_monitor=not args.smoke)
        ok = (d / "DONE").exists()
        failed += not ok
        print(f"{run.tag}: {'done' if ok else 'FAILED ' + (d / 'FAILED').read_text().strip()}")
    return 3 if failed else 0


def _cmd_sbatch(args: argparse.Namespace) -> int:
    from benchx.site import load_site
    from benchx.slurm import pack, render

    site = load_site(args.site)
    args.dest.mkdir(parents=True, exist_ok=True)
    for job in pack(_runs(args), site):
        text = render(
            job, site, scenario_file=args.scenario_path or str(args.scenario),
            site_file=args.site_path or str(args.site), out=args.out, logs=args.logs,
            code_dir=args.code_dir,
        )  # fmt: skip
        path = args.dest / f"{job.name}.sbatch"
        path.write_text(text)
        print(f"{path}  ({job.gpus} GPU, {job.minutes} min, {len(job.runs)} runs)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="benchx", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    imp = sub.add_parser("import", help="import another tool's results into results/")
    imp.add_argument("source", choices=["llmbench", "dlt", "campaign"])
    imp.add_argument("src", type=Path, help="source results directory")
    imp.add_argument("--study", required=True)
    imp.add_argument("--results", type=Path, default=ROOT / "results")
    imp.set_defaults(fn=_cmd_import)

    b = sub.add_parser("build", help="build the browser dataset from results/")
    b.add_argument("--results", type=Path, default=ROOT / "results")
    b.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "data")
    b.add_argument("--scenarios", type=Path, default=ROOT / "scenarios")
    b.set_defaults(fn=_cmd_build)

    s = sub.add_parser("schema", help="export JSON Schema for the data contracts")
    s.add_argument("--out", type=Path, default=ROOT / "schema")
    s.add_argument("--check", action="store_true", help="fail if the files are out of date")
    s.set_defaults(fn=_cmd_schema)

    c = sub.add_parser("check", help="validate results/: contracts, consistency, personal data")
    c.add_argument("--results", type=Path, default=ROOT / "results")
    c.set_defaults(fn=_cmd_check)

    sc = sub.add_parser("scenarios", help="validate and list scenario files")
    sc.add_argument("--dir", type=Path, default=ROOT / "scenarios")
    sc.set_defaults(fn=_cmd_scenarios)

    def run_args(q: argparse.ArgumentParser) -> None:
        q.add_argument("scenario", type=Path)
        q.add_argument("--variants", default=None, help="comma list (default: all)")
        q.add_argument("--repeats", default="1", help="comma list of repeat indices")
        q.add_argument("--site", type=Path, required=True)

    rs = sub.add_parser("resolve", help="print resolved runs, hashes and commands")
    run_args(rs)
    rs.set_defaults(fn=_cmd_resolve)

    ru = sub.add_parser("run", help="execute runs on this machine")
    run_args(ru)
    ru.add_argument("--out", type=Path, required=True)
    ru.add_argument("--smoke", action="store_true", help="seconds-long synthetic version (CI)")
    ru.set_defaults(fn=_cmd_run)

    sb = sub.add_parser("sbatch", help="write Slurm scripts for runs")
    run_args(sb)
    sb.add_argument("--dest", type=Path, required=True)
    sb.add_argument("--out", required=True, help="raw output root on the cluster")
    sb.add_argument("--logs", required=True, help="Slurm log directory on the cluster")
    sb.add_argument("--scenario-path", default=None, help="scenario path as seen by the job")
    sb.add_argument("--site-path", default=None, help="site path as seen by the job")
    sb.add_argument("--code-dir", default=None, help="checkout the job runs from (BENCHX_CODE)")
    sb.set_defaults(fn=_cmd_sbatch)

    args = p.parse_args(argv)
    return int(args.fn(args))
