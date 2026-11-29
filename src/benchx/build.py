"""Build the browser dataset from ``results/``.

Output layout (all paths relative to the output directory)::

    manifest.json                                entry point, the only file without a content hash
    runs.<hash>.json.gz                          RunRecords plus each run's row range per table
    capacity.<hash>.json.gz, scaling.<hash>.json.gz
    t/<study>/<table>/<column>.<hash>.arrow.gz   one Arrow IPC stream per column

Rows of every table are clustered by run (the store writes them grouped and sorted), so the
browser selects a run's rows with a zero-copy slice of a typed array, and no per-row run column
is shipped. One file per column means a view downloads only the columns it draws. Files are
gzip-compressed for transfer and named by content hash so they can be cached forever; the
browser checks the gzip magic bytes, since some servers decompress transparently.

The build is deterministic: the same results produce byte-identical output.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

from benchx.contracts import SCHEMA_VERSION, RunRecord, canonical_json, finite
from benchx.derive import scaling_pairs
from benchx.store import read_capacity, read_runs, read_table, studies
from benchx.tables import RUN_COLUMN, TABLES

DATASET_FORMAT = 1


def _gzip(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9, mtime=0) as f:
        f.write(data)
    return buf.getvalue()


def _write_hashed(out: Path, rel: str, data: bytes) -> dict[str, Any]:
    """Write ``rel`` with a content hash inserted before the extension; return its file entry."""
    digest = hashlib.sha256(data).hexdigest()
    stem, dot, ext = rel.partition(".")
    name = f"{stem}.{digest[:12]}{dot}{ext}"
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": name, "bytes": len(data), "sha256": digest}


def _arrow_column(name: str, arr: pa.Array[Any]) -> bytes:
    if pa.types.is_dictionary(arr.type):
        raise ValueError("dictionary columns are not shipped to the browser")
    sink = io.BytesIO()
    batch = pa.record_batch([arr], names=[name])
    with ipc.new_stream(sink, batch.schema) as w:
        w.write_batch(batch)
    return sink.getvalue()


def _row_ranges(table: pa.Table) -> dict[str, tuple[int, int]]:
    """Each run's [start, end) rows; fails if a run's rows are not contiguous."""
    col = table.column(RUN_COLUMN).combine_chunks()
    assert isinstance(col, pa.DictionaryArray)
    idx = np.asarray(col.indices)
    names = col.dictionary.to_pylist()
    if idx.size == 0:
        return {}
    change = np.flatnonzero(np.diff(idx)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [idx.size]])
    ranges: dict[str, tuple[int, int]] = {}
    for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
        name = str(names[int(idx[s])])
        if name in ranges:
            raise ValueError(f"rows of run {name} are not contiguous")
        ranges[name] = (s, e)
    return ranges


def scenario_docs(root: Path) -> list[dict[str, Any]]:
    """Scenario specs for the browser: parsed fields, the YAML text, and each variant's hash."""
    from benchx.scenario import load_all, resolve

    docs = []
    for sid, sc in load_all(root).items():
        doc = finite(sc.model_dump(mode="json"))
        doc["yaml"] = (root / f"{sid}.yaml").read_text()
        doc["hashes"] = {v: resolve(sc, v, 1).hash for v in sc.variants}
        docs.append(doc)
    return docs


def build(results: Path, out: Path, scenarios: Path | None = None) -> dict[str, Any]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    runs: list[RunRecord] = list(read_runs(results))
    by_id = {r.run_id: r for r in runs}
    ranges: dict[str, dict[str, tuple[int, int]]] = {r.run_id: {} for r in runs}
    tables: dict[str, list[dict[str, Any]]] = {}
    total_rows: dict[str, int] = {}
    for study in studies(results):
        for tname, spec in TABLES.items():
            table = read_table(results, tname, study)
            if table is None or table.num_rows == 0:
                continue
            for rid, rng in _row_ranges(table).items():
                if rid not in by_id:
                    raise ValueError(f"{study}/{tname}: rows for unknown run {rid}")
                ranges[rid][tname] = rng
            columns = {}
            for col in spec.columns:
                arr = table.column(col.name).combine_chunks()
                columns[col.name] = _write_hashed(
                    out,
                    f"t/{study}/{tname}/{col.name}.arrow.gz",
                    _gzip(_arrow_column(col.name, arr)),
                )
            tables.setdefault(tname, []).append(
                {"study": study, "rows": table.num_rows, "columns": columns}
            )
            total_rows[tname] = total_rows.get(tname, 0) + table.num_rows

    run_docs = []
    for r in sorted(runs, key=lambda r: r.run_id):
        doc = r.model_dump(mode="json")
        doc["rows"] = {t: list(v) for t, v in sorted(ranges[r.run_id].items())}
        run_docs.append(doc)
    files = {
        "runs": _write_hashed(out, "runs.json.gz", _gzip(canonical_json(run_docs).encode())),
        "capacity": _write_hashed(
            out,
            "capacity.json.gz",
            _gzip(
                canonical_json([c.model_dump(mode="json") for c in read_capacity(results)]).encode()
            ),
        ),
        "scaling": _write_hashed(
            out,
            "scaling.json.gz",
            _gzip(canonical_json([p.to_json() for p in scaling_pairs(runs)]).encode()),
        ),
        "scenarios": _write_hashed(
            out,
            "scenarios.json.gz",
            _gzip(canonical_json(scenario_docs(scenarios) if scenarios else []).encode()),
        ),
    }
    content = hashlib.sha256(
        canonical_json({"files": files, "tables": tables}).encode()
    ).hexdigest()
    manifest = {
        "format": DATASET_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "version": content[:16],
        "studies": studies(results),
        "counts": {
            "runs": len(runs),
            "serving_runs": sum(1 for r in runs if r.kind == "serving"),
            "training_runs": sum(1 for r in runs if r.kind == "training"),
            **{f"{t}_rows": n for t, n in sorted(total_rows.items())},
        },
        "files": files,
        "tables": tables,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest
