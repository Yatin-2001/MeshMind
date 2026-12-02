"""Hybrid BM25 + Vector Cosine RRF + Profile-Gated LLM Reranker."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from profiles.base import ProfileConfig, build_chat_model
from rag.db import init_rag_db
from rag.ingest import Embedder, build_embedder


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    source_path: str
    text: str
    rrf_score: float
    rerank_score: float | None = None

    @property
    def citation_tag(self) -> str:
        return f"[{self.doc_title} | {self.chunk_id}]"

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "source_path": self.source_path,
            "text": self.text,
            "rrf_score": round(self.rrf_score, 6),
            "rerank_score": self.rerank_score,
            "citation_tag": self.citation_tag,
        }


def _sanitize_fts_query(query: str) -> str:
    """Convert a natural-language query into a safe FTS5 OR expression."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    stop = {
        "and", "or", "not", "near", "the", "a", "an", "in", "on", "of", "to", "for", "is", "are",
    }
    clean = [t for t in tokens if len(t) > 1 and t.lower() not in stop]
    if not clean:
        clean = [t for t in tokens if t]
    if not clean:
        return ""
    return " OR ".join(f'"{t}"' for t in clean[:12])


class HybridRetriever:
    """Combines SQLite FTS5 BM25 + NumPy Cosine Similarity via RRF (k=60)."""

    def __init__(
        self,
        profile: ProfileConfig,
        embedder: Embedder | None = None,
        enable_rerank: bool | None = None,
    ) -> None:
        self.profile = profile
        self.embedder = embedder or build_embedder(profile)
        self.enable_rerank = (
            profile.rag_enable_llm_rerank if enable_rerank is None else enable_rerank
        )

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.retrieve(query, top_k=top_k)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.profile.rag_top_k
        conn: sqlite3.Connection = init_rag_db(self.profile.rag_db_path)

        try:
            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, c.text, c.embedding, d.title AS doc_title, d.source_path
                FROM chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                """
            ).fetchall()

            if not rows:
                return []

            query_vec = self.embedder.embed_query(query)
            matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            sims = matrix @ query_vec
            dense_order = np.argsort(-sims)[:15]
            dense_ranks = {rows[idx]["chunk_id"]: rank + 1 for rank, idx in enumerate(dense_order)}

            sparse_ranks: dict[str, int] = {}
            fts_query = _sanitize_fts_query(query)
            if fts_query:
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(chunks_fts) AS score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ?
                        ORDER BY score ASC
                        LIMIT 15
                        """,
                        (fts_query,),
                    ).fetchall()
                    sparse_ranks = {r["chunk_id"]: rank + 1 for rank, r in enumerate(fts_rows)}
                except sqlite3.OperationalError:
                    sparse_ranks = {}

            row_by_id = {r["chunk_id"]: r for r in rows}
            candidate_ids = set(dense_ranks) | set(sparse_ranks)
            rrf_scored: list[tuple[str, float]] = []
            for cid in candidate_ids:
                score = 0.0
                if cid in dense_ranks:
                    score += 1.0 / (60.0 + dense_ranks[cid])
                if cid in sparse_ranks:
                    score += 1.0 / (60.0 + sparse_ranks[cid])
                rrf_scored.append((cid, score))

            rrf_scored.sort(key=lambda item: item[1], reverse=True)
            top_rrf = rrf_scored[:8]

            candidates = [
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=row_by_id[cid]["doc_id"],
                    doc_title=row_by_id[cid]["doc_title"],
                    source_path=row_by_id[cid]["source_path"],
                    text=row_by_id[cid]["text"],
                    rrf_score=score,
                )
                for cid, score in top_rrf
            ]
        finally:
            conn.close()

        if self.enable_rerank and len(candidates) > k:
            candidates = self._llm_rerank(query, candidates)

        return candidates[:k]

    def _llm_rerank(
        self, query: str, candidates: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        try:
            llm = build_chat_model(self.profile, role="rerank")
            passages = "\n".join(
                f"{idx}. [{c.chunk_id}] {c.text[:280]}" for idx, c in enumerate(candidates)
            )
            prompt = (
                "Score each passage from 0 to 10 for relevance to the query. "
                "Return ONLY a JSON array of numbers in order, e.g. [8, 3, 9].\n\n"
                f"Query: {query}\n\nPassages:\n{passages}"
            )
            resp = llm.invoke(prompt)
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            match = re.search(r"\[[\d\s,.\-]+\]", raw)
            if not match:
                return candidates
            scores = json.loads(match.group(0))
            if len(scores) != len(candidates):
                return candidates

            reranked = [
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    doc_title=c.doc_title,
                    source_path=c.source_path,
                    text=c.text,
                    rrf_score=c.rrf_score,
                    rerank_score=float(s),
                )
                for c, s in zip(candidates, scores)
            ]
            reranked.sort(key=lambda c: (c.rerank_score or 0.0, c.rrf_score), reverse=True)
            return reranked
        except Exception:
            return candidates
