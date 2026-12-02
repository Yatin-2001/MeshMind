"""Incremental hash-based RAG ingestion and dynamic Knowledge Base document management."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pypdf import PdfReader

from core.fs_acl import WriteAccessDeniedError, WriteAccessGate
from profiles.base import ProfileConfig
from rag.db import init_rag_db

ALLOWED_KB_EXTENSIONS = {".md", ".txt", ".pdf"}
SCAN_KB_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class FastEmbedProvider:
    """Local offline ONNX embedder via fastembed (BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | str | None = None,
    ) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        resolved_cache = Path(cache_dir) if cache_dir else Path("data/fastembed_cache")
        resolved_cache.mkdir(parents=True, exist_ok=True)
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(resolved_cache))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = list(self._model.embed(texts))
        return _l2_normalize(np.vstack(vecs))

    def embed_query(self, text: str) -> np.ndarray:
        vecs = list(self._model.embed([text]))
        return _l2_normalize(np.asarray(vecs[0], dtype=np.float32))


class OpenAICompatibleEmbedder:
    """OpenAI / OpenRouter /v1/embeddings client (Track A optional)."""

    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        from openai import OpenAI  # type: ignore[import-not-found]

        self._client = OpenAI(base_url=base_url, api_key=api_key or "local-key")
        self._model = model_name

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        resp = self._client.embeddings.create(model=self._model, input=texts)
        vecs = [item.embedding for item in resp.data]
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        resp = self._client.embeddings.create(model=self._model, input=[text])
        return _l2_normalize(np.asarray(resp.data[0].embedding, dtype=np.float32))


def build_embedder(profile: ProfileConfig) -> Embedder:
    """Instantiate the configured embedding backend from ProfileConfig."""
    if profile.embedding_backend == "local_fastembed":
        return FastEmbedProvider(
            model_name=profile.embedding_model,
            cache_dir=profile.data_dir / "fastembed_cache",
        )
    if profile.embedding_backend == "openai_compatible":
        base_url = profile.embedding_base_url or profile.base_url
        api_key = profile.embedding_api_key or profile.api_key
        return OpenAICompatibleEmbedder(
            base_url=base_url,
            api_key=api_key,
            model_name=profile.embedding_model,
        )
    raise ValueError(f"Unsupported embedding backend: {profile.embedding_backend}")


def sanitize_kb_filename(filename: str) -> str:
    """Validate and sanitize a KB filename, rejecting path traversals and bad extensions."""
    raw = str(filename or "").strip()
    if not raw:
        raise ValueError("Filename must not be empty.")
    if ".." in Path(raw).parts or "/" in raw or "\\" in raw:
        raise WriteAccessDeniedError(f"Unsafe path traversal in filename: {filename!r}")

    base = Path(raw).name
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_KB_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_KB_EXTENSIONS)}"
        )

    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(base).stem).strip("._-")
    if not stem:
        stem = "document"
    return f"{stem}{ext}"


def load_document_text(path: Path) -> tuple[str, str]:
    """Load text and extract a clean title from MD, TXT, or PDF files."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        title = path.stem.replace("_", " ").title()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                break
        return title, text

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages).strip()
        title = path.stem.replace("_", " ").title()
        return title, text

    raise ValueError(f"Unsupported file extension: {path.suffix}")


def chunk_text(
    text: str,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
) -> list[str]:
    """Split text using a sliding character window with clean whitespace boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            ws = cleaned.rfind(" ", start + step // 2, end)
            nl = cleaned.rfind("\n", start + step // 2, end)
            cut = max(ws, nl)
            if cut > start:
                end = cut
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def _slugify_doc_id(path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", path.stem).strip("_").lower()
    return stem or "doc"


def ingest_single_file(
    file_path: Path,
    kb_dir: Path,
    conn: sqlite3.Connection,
    embedder: Embedder,
    *,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
) -> dict[str, Any]:
    """Incrementally index or transactionally update a single file in SQLite RAG DB."""
    rel_path = file_path.relative_to(kb_dir).as_posix()
    size_bytes = file_path.stat().st_size
    title, text = load_document_text(file_path)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    existing = conn.execute(
        "SELECT doc_id, content_hash, chunk_count FROM documents WHERE source_path = ?",
        (rel_path,),
    ).fetchone()

    if existing and existing["content_hash"] == content_hash:
        return {
            "doc_id": existing["doc_id"],
            "filename": file_path.name,
            "title": title,
            "status": "unchanged",
            "chunk_count": int(existing["chunk_count"]),
            "content_hash": content_hash,
        }

    doc_id = existing["doc_id"] if existing else _slugify_doc_id(file_path)
    if not existing:
        collision = conn.execute(
            "SELECT source_path FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if collision and collision["source_path"] != rel_path:
            doc_id = f"{doc_id}_{hashlib.sha256(rel_path.encode()).hexdigest()[:6]}"

    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embedder.embed_documents(chunks) if chunks else np.empty((0, 0), dtype=np.float32)
    now = int(time.time())

    with conn:
        if existing:
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

        conn.execute(
            """
            INSERT INTO documents (doc_id, title, source_path, content_hash, ingested_at, size_bytes, chunk_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, title, rel_path, content_hash, now, size_bytes, len(chunks)),
        )

        for idx, (chunk_str, emb_vec) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}#c{idx}"
            token_est = max(1, len(chunk_str) // 4)
            emb_bytes = np.asarray(emb_vec, dtype=np.float32).tobytes()
            conn.execute(
                """
                INSERT INTO chunks (chunk_id, doc_id, chunk_index, text, embedding, token_estimate)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chunk_id, doc_id, idx, chunk_str, emb_bytes, token_est),
            )
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, doc_id, text) VALUES (?, ?, ?)",
                (chunk_id, doc_id, chunk_str),
            )

    return {
        "doc_id": doc_id,
        "filename": file_path.name,
        "title": title,
        "status": "updated" if existing else "indexed",
        "chunk_count": len(chunks),
        "content_hash": content_hash,
    }


def add_document(
    source_path_or_bytes: Path | bytes,
    filename: str,
    kb_dir: Path,
    db_path: Path,
    acl_gate: WriteAccessGate,
    embedder: Embedder | None = None,
    *,
    chunk_size: int = 350,
    chunk_overlap: int = 50,
) -> dict[str, Any]:
    """Validate, write via WriteAccessGate, and immediately index a KB document."""
    safe_name = sanitize_kb_filename(filename)

    if isinstance(source_path_or_bytes, Path):
        raw_bytes = source_path_or_bytes.read_bytes()
    elif isinstance(source_path_or_bytes, (bytes, bytearray)):
        raw_bytes = bytes(source_path_or_bytes)
    else:
        raise TypeError("source_path_or_bytes must be a Path or bytes")

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    kb_dir.mkdir(parents=True, exist_ok=True)
    target_path = kb_dir / safe_name
    acl_gate.write_bytes("kb_ingestor", target_path, raw_bytes)

    if embedder is None:
        embedder = FastEmbedProvider()

    conn = init_rag_db(db_path)
    try:
        return ingest_single_file(
            target_path,
            kb_dir,
            conn,
            embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    finally:
        conn.close()


def ensure_kb_indexed(
    profile: ProfileConfig,
    embedder: Embedder | None = None,
) -> dict[str, int]:
    """Incrementally index all MD/TXT/PDF files in profile.kb_dir and prune deleted docs."""
    profile.ensure_directories()
    conn: sqlite3.Connection = init_rag_db(profile.rag_db_path)
    embedder = embedder or build_embedder(profile)

    files = sorted(
        p
        for p in profile.kb_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SCAN_KB_EXTENSIONS
    )
    active_rel_paths = {p.relative_to(profile.kb_dir).as_posix() for p in files}

    stats = {"scanned": len(files), "indexed": 0, "skipped": 0, "pruned": 0, "chunks_written": 0}

    try:
        db_docs = conn.execute("SELECT doc_id, source_path FROM documents").fetchall()
        for row in db_docs:
            if row["source_path"] not in active_rel_paths:
                with conn:
                    conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (row["doc_id"],))
                    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (row["doc_id"],))
                    conn.execute("DELETE FROM documents WHERE doc_id = ?", (row["doc_id"],))
                stats["pruned"] += 1

        for file_path in files:
            res = ingest_single_file(
                file_path,
                profile.kb_dir,
                conn,
                embedder,
                chunk_size=profile.chunk_size_chars,
                chunk_overlap=profile.chunk_overlap_chars,
            )
            if res["status"] == "unchanged":
                stats["skipped"] += 1
            else:
                stats["indexed"] += 1
                stats["chunks_written"] += int(res["chunk_count"])
    finally:
        conn.close()

    return stats


def list_documents(db_path: Path) -> list[dict[str, Any]]:
    """Return metadata for all indexed documents in meshmind_rag.db."""
    conn = init_rag_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT doc_id, title, source_path, content_hash, ingested_at, size_bytes, chunk_count
            FROM documents
            ORDER BY ingested_at DESC, doc_id ASC
            """
        ).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "title": r["title"],
                "filename": Path(r["source_path"]).name,
                "source_path": r["source_path"],
                "content_hash": r["content_hash"],
                "ingested_at": int(r["ingested_at"]),
                "size_bytes": int(r["size_bytes"]),
                "chunk_count": int(r["chunk_count"]),
            }
            for r in rows
        ]
    finally:
        conn.close()


def delete_document(
    doc_id: str,
    kb_dir: Path,
    db_path: Path,
    acl_gate: WriteAccessGate,
) -> bool:
    """Delete a KB document file via WriteAccessGate and cascade DB + FTS5 cleanup."""
    conn = init_rag_db(db_path)
    try:
        row = conn.execute(
            "SELECT doc_id, source_path FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if not row:
            return False

        target_file = kb_dir / row["source_path"]
        acl_gate.delete_file("kb_ingestor", target_file)

        with conn:
            conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return True
    finally:
        conn.close()
