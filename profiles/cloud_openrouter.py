"""Track A — Full Cloud Profile (OpenRouter + Langfuse Cloud)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from profiles.base import EmbeddingBackend, ProfileConfig

AVAILABLE_CLOUD_MODELS: list[dict[str, Any]] = [
    {
        "id": "openai/gpt-4o-mini",
        "label": "GPT-4o Mini (Default — Fast & Reliable Schema)",
        "price_per_1k_prompt": 0.00015,
        "price_per_1k_completion": 0.00060,
    },
    {
        "id": "deepseek/deepseek-chat",
        "label": "DeepSeek Chat V3 (Strong Reasoning)",
        "price_per_1k_prompt": 0.00027,
        "price_per_1k_completion": 0.00110,
    },
    {
        "id": "anthropic/claude-3.5-haiku",
        "label": "Claude 3.5 Haiku (Crisp Synthesis)",
        "price_per_1k_prompt": 0.00080,
        "price_per_1k_completion": 0.00400,
    },
    {
        "id": "google/gemini-2.0-flash-001",
        "label": "Gemini 2.0 Flash (Low Latency)",
        "price_per_1k_prompt": 0.00010,
        "price_per_1k_completion": 0.00040,
    },
    {
        "id": "qwen/qwen-2.5-72b-instruct",
        "label": "Qwen 2.5 72B Instruct",
        "price_per_1k_prompt": 0.00035,
        "price_per_1k_completion": 0.00040,
    },
    {
        "id": "openrouter/free",
        "label": "OpenRouter Free Router (Auto — Structured Outputs)",
        "price_per_1k_prompt": 0.0,
        "price_per_1k_completion": 0.0,
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "label": "Gemma 4 26B A4B (Free — Fast & Structured)",
        "price_per_1k_prompt": 0.0,
        "price_per_1k_completion": 0.0,
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Gemma 4 31B IT (Free — Strong Synthesis)",
        "price_per_1k_prompt": 0.0,
        "price_per_1k_completion": 0.0,
    },
    {
        "id": "nvidia/nemotron-3.5-lightning:free",
        "label": "Nemotron 3.5 Lightning (Free — 1M Context)",
        "price_per_1k_prompt": 0.0,
        "price_per_1k_completion": 0.0,
    },
    {
        "id": "liquid/lfm-3-1.7b:free",
        "label": "LFM3 1.7B (Free — Compact Worker)",
        "price_per_1k_prompt": 0.0,
        "price_per_1k_completion": 0.0,
    }
]


def _lookup_model_pricing(model_id: str) -> tuple[float, float]:
    for entry in AVAILABLE_CLOUD_MODELS:
        if entry["id"] == model_id:
            return float(entry["price_per_1k_prompt"]), float(entry["price_per_1k_completion"])
    return 0.00015, 0.00060


def get_cloud_profile(
    *,
    supervisor_model_override: str | None = None,
    worker_model_override: str | None = None,
    runtime_context: dict[str, Any] | None = None,
    require_api_key: bool = True,
) -> ProfileConfig:
    """Load the OpenRouter + Langfuse Cloud runtime profile from environment."""
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if require_api_key and not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file or environment."
        )

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
    supervisor_model = (
        supervisor_model_override
        or os.getenv("CLOUD_SUPERVISOR_MODEL", "openai/gpt-4o-mini").strip()
        or "openai/gpt-4o-mini"
    )
    worker_model = (
        worker_model_override
        or os.getenv("CLOUD_WORKER_MODEL", "openai/gpt-4o-mini").strip()
        or "openai/gpt-4o-mini"
    )

    p_prompt, p_comp = _lookup_model_pricing(supervisor_model)

    headers = {
        "HTTP-Referer": os.getenv("CLOUD_SITE_URL", "https://github.com/meshmind/meshmind"),
        "X-Title": os.getenv("CLOUD_APP_NAME", "MeshMind"),
    }

    raw_backend = os.getenv("EMBEDDING_BACKEND", "local_fastembed").strip()
    embedding_backend: EmbeddingBackend = (
        raw_backend  # type: ignore[assignment]
        if raw_backend in {"local_fastembed", "openai_compatible"}
        else "local_fastembed"
    )

    langfuse_pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip() or None
    langfuse_sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip() or None
    langfuse_enabled = (
        os.getenv("LANGFUSE_ENABLED", "true").lower() == "true"
        and bool(langfuse_pk and langfuse_sk)
    )

    run_dir: Path | None = None
    if runtime_context and runtime_context.get("run_dir"):
        run_dir = Path(runtime_context["run_dir"])

    return ProfileConfig(
        name="cloud_openrouter",
        track_name="cloud",
        base_url=base_url,
        api_key=api_key or "test-openrouter-key",
        supervisor_model=supervisor_model,
        worker_model=worker_model,
        analysis_model=supervisor_model,
        synthesis_model=supervisor_model,
        rerank_model=worker_model,
        max_research_queries=3,
        max_kb_queries=3,
        max_skill_calls=3,
        max_search_results=5,
        max_snippet_chars=4000,
        rag_top_k=6,
        rag_enable_llm_rerank=True,
        chunk_size_chars=350,
        chunk_overlap_chars=50,
        category_char_caps={"kb": 12000, "research": 12000, "skills": 6000},
        max_tokens_supervisor=6000,
        max_tokens_worker=3000,
        max_tokens_per_turn=None,
        strict_turn_budget=False,
        total_token_ceiling=150000,
        max_revisions=2,
        groundedness_threshold=7,
        recursion_limit=40,
        skill_catalog_mode="full",
        prompt_style="verbose",
        concise_prompts=False,
        telemetry_mode="langfuse_cloud_and_jsonl",
        price_per_1k_prompt=p_prompt,
        price_per_1k_completion=p_comp,
        temperature=0.2,
        request_timeout_s=45.0,
        max_retries=2,
        embedding_backend=embedding_backend,
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        embedding_base_url=os.getenv("OPENAI_EMBEDDING_BASE_URL", base_url).strip(),
        embedding_api_key=os.getenv("OPENAI_EMBEDDING_API_KEY", api_key).strip(),
        langfuse_enabled=langfuse_enabled,
        langfuse_host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip(),
        langfuse_public_key=langfuse_pk,
        langfuse_secret_key=langfuse_sk,
        default_headers_supervisor=headers,
        default_headers_worker=headers,
        run_dir=run_dir,
    )


def build_langfuse_handler(profile: ProfileConfig, thread_id: str) -> Any | None:
    """Create a Langfuse Cloud CallbackHandler on Track A only; never on Track B."""
    if profile.track_name != "cloud" or not profile.langfuse_enabled:
        return None
    try:
        from langfuse.langchain import CallbackHandler  # type: ignore[import-not-found]

        return CallbackHandler(
            public_key=profile.langfuse_public_key,
            secret_key=profile.langfuse_secret_key,
            host=profile.langfuse_host,
            session_id=thread_id,
            tags=["meshmind", profile.name],
        )
    except Exception:
        return None
