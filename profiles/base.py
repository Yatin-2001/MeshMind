"""Base profile configuration and ChatOpenAI factory for MeshMind."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI


EmbeddingBackend = Literal["local_fastembed", "openai_compatible"]
TrackName = Literal["cloud", "edge"]
CatalogMode = Literal["full", "terse"]
PromptStyle = Literal["verbose", "terse"]
TelemetryMode = Literal["langfuse_cloud_and_jsonl", "jsonl_only"]


@dataclass(frozen=True)
class ProfileConfig:
    """Single source of truth for all runtime models, budgets, thresholds, and paths."""

    name: str
    track_name: TrackName
    base_url: str
    api_key: str

    # Model assignments
    supervisor_model: str
    worker_model: str
    analysis_model: str
    synthesis_model: str
    rerank_model: str

    # Query & retrieval budgets
    max_research_queries: int = 3
    max_kb_queries: int = 3
    max_skill_calls: int = 3
    max_search_results: int = 5
    max_snippet_chars: int = 4000
    rag_top_k: int = 6
    rag_enable_llm_rerank: bool = True
    chunk_size_chars: int = 350
    chunk_overlap_chars: int = 50

    # Context & token budgets
    category_char_caps: dict[str, int] = field(
        default_factory=lambda: {"kb": 12000, "research": 12000, "skills": 6000}
    )
    max_tokens_supervisor: int = 2500
    max_tokens_worker: int = 1200
    max_tokens_per_turn: int | None = None
    strict_turn_budget: bool = False
    total_token_ceiling: int = 150000
    max_revisions: int = 2
    groundedness_threshold: int = 7
    recursion_limit: int = 40

    # Prompt & skill catalog style
    skill_catalog_mode: CatalogMode = "full"
    prompt_style: PromptStyle = "verbose"
    concise_prompts: bool = False

    # Telemetry & pricing
    telemetry_mode: TelemetryMode = "langfuse_cloud_and_jsonl"
    price_per_1k_prompt: float = 0.00015
    price_per_1k_completion: float = 0.00060

    # LLM client settings
    temperature: float = 0.2
    request_timeout_s: float = 45.0
    max_retries: int = 2

    # Embedding configuration
    embedding_backend: EmbeddingBackend = "local_fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None

    # Observability (Track A only)
    langfuse_enabled: bool = True
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None

    # Extra HTTP headers
    default_headers_supervisor: dict[str, str] = field(default_factory=dict)
    default_headers_worker: dict[str, str] = field(default_factory=dict)

    # Workspace & optional EdgeAnalyzer run directory
    kb_dir: Path = field(default_factory=lambda: Path(os.getenv("MESHMIND_KB_DIR", "knowledge_base")))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("MESHMIND_DATA_DIR", "data")))
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("MESHMIND_OUTPUT_DIR", "outputs")))
    run_dir: Path | None = None

    @property
    def max_results(self) -> int:
        return self.max_search_results

    @property
    def max_page_chars(self) -> int:
        return self.max_snippet_chars

    @property
    def supervisor_headers(self) -> dict[str, str]:
        return self.default_headers_supervisor

    @property
    def worker_headers(self) -> dict[str, str]:
        return self.default_headers_worker

    @property
    def rag_db_path(self) -> Path:
        return self.data_dir / "meshmind_rag.db"

    @property
    def checkpoints_db_path(self) -> Path:
        return self.data_dir / "meshmind_checkpoints.db"

    @property
    def vault_dir(self) -> Path:
        return self.output_dir / "vault"

    @property
    def actions_dir(self) -> Path:
        return self.output_dir / "actions"

    @property
    def telemetry_jsonl_path(self) -> Path:
        return self.output_dir / "telemetry.jsonl"

    def ensure_directories(self) -> None:
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.actions_dir.mkdir(parents=True, exist_ok=True)
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)


def build_chat_model(
    profile: ProfileConfig,
    role: Literal["supervisor", "worker", "analysis", "synthesis", "rerank"],
    *,
    requires_structured_output: bool = False,
    session_id: str | None = None,
    trace_id: str | None = None,
    run_id: str | None = None,
) -> "ChatOpenAI":
    """Instantiate a ChatOpenAI client configured for /v1/chat/completions with correlation headers."""
    from langchain_openai import ChatOpenAI

    model_map = {
        "supervisor": profile.supervisor_model,
        "worker": profile.worker_model,
        "analysis": profile.analysis_model,
        "synthesis": profile.synthesis_model,
        "rerank": profile.rerank_model,
    }
    is_worker = role in {"worker", "rerank"}
    base_headers = dict(
        profile.default_headers_worker if is_worker else profile.default_headers_supervisor
    )

    if profile.track_name == "edge":
        base_headers["x-edge-privacy"] = "local_only"
        base_headers["x-edge-agent-role"] = "worker" if is_worker else "supervisor"

    if session_id:
        base_headers["x-edge-session-id"] = str(session_id)
    if trace_id:
        base_headers["x-edge-trace-id"] = str(trace_id)
    if run_id:
        base_headers["x-edge-run-id"] = str(run_id)
    if requires_structured_output:
        base_headers["x-edge-requires-structured-output"] = "true"

    max_tokens = profile.max_tokens_worker if is_worker else profile.max_tokens_supervisor
    extra_body = (
        {"reasoning": {"effort": "low"}} if profile.track_name == "cloud" else None
    )

    return ChatOpenAI(
        model=model_map[role],
        base_url=profile.base_url,
        api_key=profile.api_key,
        temperature=profile.temperature,
        max_tokens=max_tokens,
        timeout=profile.request_timeout_s,
        max_retries=profile.max_retries,
        use_responses_api=False,
        default_headers=base_headers or None,
        extra_body=extra_body,
    )