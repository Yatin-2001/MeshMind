"""Deterministic non-LLM citation extractor and allowlist validator."""

from __future__ import annotations

import re
from typing import Any

CHUNK_CITE_RE = re.compile(r"\[(?:[^|\]]+\|\s*)?([a-zA-Z0-9_-]+#c\d+)\s*\]")
URL_CITE_RE = re.compile(r"https?://[^\s\)\]>\"']+")


def audit_citations(
    report_text: str,
    research_findings: list[dict[str, Any]],
    knowledge_chunks: list[dict[str, Any]],
    skill_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically verify inline chunk IDs and URLs against retrieved context."""
    valid_chunk_ids = {
        str(c["chunk_id"]).strip()
        for c in knowledge_chunks
        if isinstance(c, dict) and c.get("chunk_id")
    }
    valid_urls: set[str] = set()
    for f in research_findings:
        if not isinstance(f, dict):
            continue
        for src in f.get("sources", []) or []:
            if isinstance(src, dict) and src.get("url"):
                valid_urls.add(str(src["url"]).strip().rstrip("/"))

    used_simulated_data = False
    for sr in skill_results:
        if not isinstance(sr, dict):
            continue
        if sr.get("simulated") is True:
            used_simulated_data = True
        data = sr.get("data") if isinstance(sr.get("data"), dict) else {}
        if data.get("simulated") is True:
            used_simulated_data = True
        for q in data.get("quotes", []) or []:
            if isinstance(q, dict):
                if q.get("simulated") is True:
                    used_simulated_data = True
                if q.get("source_url"):
                    valid_urls.add(str(q["source_url"]).strip().rstrip("/"))

    cited_chunks = CHUNK_CITE_RE.findall(report_text or "")
    raw_urls = URL_CITE_RE.findall(report_text or "")

    valid: list[str] = []
    hallucinated: list[str] = []

    for cid in cited_chunks:
        if cid in valid_chunk_ids:
            valid.append(cid)
        else:
            hallucinated.append(cid)

    for raw_url in raw_urls:
        if "<" in raw_url or ">" in raw_url:
            continue
        clean_url = raw_url.rstrip(".,;:!?`")
        if clean_url.rstrip("/") in valid_urls:
            valid.append(clean_url)
        else:
            hallucinated.append(clean_url)

    unique_valid = sorted(set(valid))
    unique_hallucinated = sorted(set(hallucinated))
    total = len(unique_valid) + len(unique_hallucinated)
    integrity_rate = 1.0 if total == 0 else round(len(unique_valid) / total, 4)

    return {
        "valid_citations": unique_valid,
        "hallucinated_citations": unique_hallucinated,
        "invalid_citations": unique_hallucinated,
        "citation_integrity_rate": integrity_rate,
        "used_simulated_data": used_simulated_data,
    }
