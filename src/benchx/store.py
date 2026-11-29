"""The ``results/`` store: immutable, reviewed raw results, one directory per study.

Layout::

    results/<study>/runs.jsonl          RunRecord per line, sorted by run_id
    results/<study>/capacity.jsonl      CapacitySearch per line (serving studies with searches)
    results/<study>/<table>.parquet     columnar tables from benchx.tables, rows grouped by run
    results/<study>/IMPORT.json         what produced the study: importer, inputs, skipped files

Writes are deterministic (sorted rows, fixed Parquet options, no timestamps in file metadata),
so re-importing unchanged sources leaves git with nothing to commit.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from benchx.contracts import CapacitySearch, RunRecord, canonical_json
from benchx.tables import RUN_COLUMN, TABLES, Table

PARQUET_OPTIONS: dict[str, Any] = {
    "compression": "zstd",
    "compression_level": 9,
    "use_dictionary": [RUN_COLUMN],
    "write_statistics": True,
    "row_group_size": 1 << 20,
    "data_page_size": 1 << 20,
}

Columns = Mapping[str, npt.ArrayLike]


@dataclass
class StudyWriter:
    """Collects one study's runs and table rows, then writes them in one go."""

    study: str
    runs: list[RunRecord] = field(default_factory=list)
    capacity: list[CapacitySearch] = field(default_factory=list)
    _rows: dict[str, list[tuple[str, Columns]]] = field(default_factory=dict)

    def add_run(self, run: RunRecord) -> None:
        if run.study != self.study:
            raise ValueError(f"run {run.run_id} belongs to study {run.study}, not {self.study}")
        self.runs.append(run)

    def add_rows(self, table: str, run_id: str, columns: Columns) -> None:
        spec = TABLES[table]
        names = {c.name for c in spec.columns}
        if set(columns) != names:
            raise ValueError(
                f"{table} rows for {run_id}: expected {sorted(names)}, got {sorted(columns)}"
            )
        lengths = {len(np.asarray(v)) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"{table} rows for {run_id}: ragged columns {lengths}")
        self._rows.setdefault(table, []).append((run_id, columns))

    def write(self, root: Path, *, provenance: dict[str, Any]) -> dict[str, int]:
        ids = [r.run_id for r in self.runs]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate run ids: {sorted(dupes)[:5]}")
        known = set(ids)
        out = root / self.study
        out.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {"runs": len(self.runs)}
        _write_jsonl(out / "runs.jsonl", sorted(self.runs, key=_run_key))
        if self.capacity:
            _write_jsonl(out / "capacity.jsonl", sorted(self.capacity, key=_search_key))
            counts["capacity"] = len(self.capacity)
        for name, parts in sorted(self._rows.items()):
            missing = {rid for rid, _ in parts} - known
            if missing:
                raise ValueError(f"{name} rows reference unknown runs: {sorted(missing)[:5]}")
            table = _to_arrow(TABLES[name], sorted(parts, key=lambda p: p[0]))
            pq.write_table(table, out / f"{name}.parquet", **PARQUET_OPTIONS)
            counts[name] = table.num_rows
        stale = {p.stem for p in out.glob("*.parquet")} - set(self._rows)
        for name in stale:
            (out / f"{name}.parquet").unlink()
        meta = {"study": self.study, "counts": counts, **provenance}
        (out / "IMPORT.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        return counts


def _run_key(r: RunRecord) -> str:
    return r.run_id


def _search_key(c: CapacitySearch) -> str:
    return c.search_id


def _write_jsonl(path: Path, items: Sequence[RunRecord] | Sequence[CapacitySearch]) -> None:
    with path.open("w") as f:
        for item in items:
            f.write(canonical_json(item.model_dump(mode="json")) + "\n")


def _to_arrow(spec: Table, parts: Sequence[tuple[str, Columns]]) -> pa.Table:
    run_ids = [rid for rid, _ in parts]
    lengths = [len(np.asarray(next(iter(cols.values())))) for _, cols in parts]
    indices = np.repeat(np.arange(len(parts), dtype=np.int32), lengths)
    arrays: list[pa.Array[Any]] = [
        pa.DictionaryArray.from_arrays(
            pa.array(indices, pa.int32()), pa.array(run_ids, pa.string())
        )
    ]
    for col in spec.columns:
        np_type = col.type.to_pandas_dtype()
        data = np.concatenate([np.asarray(cols[col.name], dtype=np_type) for _, cols in parts])
        arrays.append(pa.array(data, type=col.type))
    return pa.Table.from_arrays(arrays, schema=spec.schema)


def studies(root: Path) -> list[str]:
    return sorted(p.parent.name for p in root.glob("*/runs.jsonl"))


def read_runs(root: Path, study: str | None = None) -> Iterator[RunRecord]:
    for name in [study] if study else studies(root):
        with (root / name / "runs.jsonl").open() as f:
            for line in f:
                yield RunRecord.model_validate_json(line)


def read_capacity(root: Path, study: str | None = None) -> Iterator[CapacitySearch]:
    for name in [study] if study else studies(root):
        path = root / name / "capacity.jsonl"
        if path.exists():
            with path.open() as f:
                for line in f:
                    yield CapacitySearch.model_validate_json(line)


def read_table(root: Path, table: str, study: str | None = None) -> pa.Table | None:
    """One table across studies (or for one study); ``None`` if no study has it."""
    parts = [
        pq.read_table(p)
        for name in ([study] if study else studies(root))
        if (p := root / name / f"{table}.parquet").exists()
    ]
    if not parts:
        return None
    return pa.concat_tables(parts, promote_options="permissive").unify_dictionaries()
