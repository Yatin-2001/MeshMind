"""Hybrid RAG engine (SQLite WAL + FTS5 + Vector Cosine + RRF + Dynamic KB Upload)."""

from rag.db import init_rag_db
from rag.ingest import (
    add_document,
    delete_document,
    ensure_kb_indexed,
    list_documents,
    sanitize_kb_filename,
)
from rag.retriever import HybridRetriever, RetrievedChunk

__all__ = [
    "init_rag_db",
    "add_document",
    "delete_document",
    "ensure_kb_indexed",
    "list_documents",
    "sanitize_kb_filename",
    "HybridRetriever",
    "RetrievedChunk",
]
