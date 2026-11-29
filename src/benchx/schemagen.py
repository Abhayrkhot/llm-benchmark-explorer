"""Export the data contracts as JSON Schema files for the web app's code generator."""

from __future__ import annotations

import json
from pathlib import Path

from benchx.contracts import SCHEMAS, json_schema
from benchx.tables import tables_json


def rendered() -> dict[str, str]:
    files = {
        f"{name}.schema.json": json.dumps(json_schema(name), indent=2, sort_keys=True) + "\n"
        for name in SCHEMAS
    }
    files["tables.json"] = json.dumps(tables_json(), indent=2, sort_keys=True) + "\n"
    return files


def write(out: Path, *, check: bool = False) -> list[str]:
    """Write (or, with ``check``, compare) the schema files; return the names that differ."""
    stale = []
    for name, text in rendered().items():
        path = out / name
        if not path.exists() or path.read_text() != text:
            stale.append(name)
            if not check:
                out.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    return stale
