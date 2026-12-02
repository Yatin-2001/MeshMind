"""Single SQLite connection factory enforcing WAL, busy_timeout, and foreign keys."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

PRAGMA_STATEMENTS = (
    "PRAGMA journal_mode = WAL;",
    "PRAGMA busy_timeout = 5000;",
    "PRAGMA synchronous = NORMAL;",
    "PRAGMA foreign_keys = ON;",
)


def open_sqlite(db_path: Path | str, *, check_same_thread: bool = False) -> sqlite3.Connection:
    """Open a synchronous SQLite connection with standardized WAL & concurrency PRAGMAs."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=check_same_thread, timeout=10.0)
    conn.row_factory = sqlite3.Row
    for stmt in PRAGMA_STATEMENTS:
        conn.execute(stmt)
    return conn


async def open_async_sqlite(db_path: Path | str) -> Any:
    """Open an aiosqlite connection with the exact same WAL & concurrency PRAGMAs."""
    import aiosqlite  # type: ignore[import-not-found]

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    for stmt in PRAGMA_STATEMENTS:
        await conn.execute(stmt)
    await conn.commit()
    return conn
