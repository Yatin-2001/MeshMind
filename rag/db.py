"""SQLite WAL + FTS5 + embedding BLOB schema for MeshMind Hybrid RAG."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from core.sqlite_factory import open_sqlite

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    ingested_at INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    token_estimate INTEGER NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    text,
    tokenize = 'porter unicode61'
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection via the shared connection factory."""
    return open_sqlite(db_path, check_same_thread=False)


def init_rag_db(db_path: Path) -> sqlite3.Connection:
    """Initialize or migrate the Hybrid RAG SQLite schema and return the connection."""
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)

    cols = {row["name"] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
    if "size_bytes" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN size_bytes INTEGER NOT NULL DEFAULT 0")
    if "chunk_count" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN chunk_count INTEGER NOT NULL DEFAULT 0")

    conn.commit()
    return conn
