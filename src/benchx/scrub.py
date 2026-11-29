"""Remove personal identifiers (cluster usernames in paths) from imported data.

Results in this repository are public. Source files written on a cluster embed paths like
``/scratch/<user>/...`` and ``/home/<user>/...``; these are rewritten to ``$USER``. Usernames to
remove come from ``BENCHX_SCRUB_USERS`` (comma-separated) so they never appear in this code.
:func:`find_leaks` is the check CI runs over ``results/``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_PATH_USER = re.compile(r"(/(?:scratch|home|work|projects)/)(?!\$USER\b)([A-Za-z0-9._-]+)")


def scrub_users() -> list[str]:
    return [u.strip() for u in os.environ.get("BENCHX_SCRUB_USERS", "").split(",") if u.strip()]


def scrub_str(s: str, users: Iterable[str] = ()) -> str:
    s = _PATH_USER.sub(lambda m: m.group(1) + "$USER", s)
    for u in users:
        s = s.replace(u, "$USER")
    return s


def scrub[T](obj: T, users: Iterable[str] | None = None) -> T:
    """Recursively scrub every string in a JSON-like structure."""
    us = list(scrub_users() if users is None else users)
    return _scrub(obj, us)  # type: ignore[no-any-return]


def _scrub(obj: Any, users: list[str]) -> Any:
    if isinstance(obj, str):
        return scrub_str(obj, users)
    if isinstance(obj, dict):
        return {k: _scrub(v, users) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_scrub(v, users) for v in obj)
    return obj


def find_leaks(root: Path, users: Iterable[str] = ()) -> list[str]:
    """Text files under ``root`` that still contain a user path or a listed username."""
    us = list(users)
    leaks = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix not in {".json", ".jsonl", ".md", ".txt", ".yaml", ".yml"}:
            continue
        text = p.read_text(errors="replace")
        if _PATH_USER.search(text) or any(u in text for u in us):
            leaks.append(str(p))
    return leaks
