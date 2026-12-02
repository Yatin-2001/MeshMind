"""Track B — Lightweight Edge-Mesh Profile (EdgeAnalyzer Local OpenAI-Compatible Gateway)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from profiles.base import ProfileConfig


def get_edge_profile(
    runtime_context: dict[str, Any] | None = None,
    *,
    routing_mode_override: str | None = None,
) -> ProfileConfig:
    """Load the local EdgeAnalyzer Mesh profile, injecting runtime_context when spawned by edge_runner."""
    load_dotenv()

    ctx = runtime_context or {}
    ctx_inputs = ctx.get("inputs") if isinstance(ctx.get("inputs"), dict) else {}

    base_url = (
        str(ctx.get("mesh_base_url") or "").strip()
        or os.getenv("OPENAI_BASE_URL", "").strip()
        or os.getenv("EDGE_MESH_BASE_URL", "http://127.0.0.1:8080/v1").strip()
        or "http://127.0.0.1:8080/v1"
    )

    api_key = (
        str(ctx.get("mesh_api_key") or "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
        or os.getenv("EDGE_MESH_API_KEY", "edge-local-admin-key").strip()
        or "edge-local-admin-key"
    )

    routing_mode = (
        (routing_mode_override or "").strip().lower()
        or str(ctx_inputs.get("routing_mode") or "").strip().lower()
        or os.getenv("EDGE_ROUTING_MODE", "hybrid").strip().lower()
        or "hybrid"
    )

    configured_sup = os.getenv("EDGE_SUPERVISOR_MODEL", "mesh/supervisor").strip() or "mesh/supervisor"
    configured_wrk = os.getenv("EDGE_WORKER_MODEL", "mesh/worker").strip() or "mesh/worker"

    if routing_mode == "auto":
        supervisor_model = "mesh/auto"
        worker_model = "mesh/auto"
    elif routing_mode == "supervisor_only":
        supervisor_model = configured_sup
        worker_model = configured_sup
    else:
        supervisor_model = configured_sup
        worker_model = configured_wrk

    supervisor_headers = {
        "x-edge-privacy": "local_only",
        "x-edge-agent-role": "supervisor",
    }
    worker_headers = {
        "x-edge-privacy": "local_only",
        "x-edge-agent-role": "worker",
    }

    run_dir: Path | None = None
    if ctx.get("run_dir"):
        run_dir = Path(ctx["run_dir"])

    return ProfileConfig(
        name="edge_local",
        track_name="edge",
        base_url=base_url,
        api_key=api_key,
        supervisor_model=supervisor_model,
        worker_model=worker_model,
        analysis_model=supervisor_model,
        synthesis_model=supervisor_model,
        rerank_model=worker_model,
        max_research_queries=1,
        max_kb_queries=2,
        max_skill_calls=3,
        max_search_results=2,
        max_snippet_chars=800,
        rag_top_k=5,
        rag_enable_llm_rerank=False,
        chunk_size_chars=500,
        chunk_overlap_chars=80,
        category_char_caps={"kb": 2200, "research": 2200, "skills": 1000},
        max_tokens_supervisor=1500,
        max_tokens_worker=600,
        max_tokens_per_turn=2200,
        strict_turn_budget=False,
        total_token_ceiling=14000,
        max_revisions=1,
        groundedness_threshold=6,
        recursion_limit=18,
        skill_catalog_mode="terse",
        prompt_style="terse",
        concise_prompts=True,
        telemetry_mode="jsonl_only",
        price_per_1k_prompt=0.0,
        price_per_1k_completion=0.0,
        temperature=0.2,
        request_timeout_s=90.0,
        max_retries=2,
        embedding_backend="local_fastembed",
        embedding_model=os.getenv("EDGE_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        embedding_base_url=None,
        embedding_api_key=None,
        langfuse_enabled=False,
        default_headers_supervisor=supervisor_headers,
        default_headers_worker=worker_headers,
        run_dir=run_dir,
    )
