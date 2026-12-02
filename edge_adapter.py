"""EdgeAnalyzer MVP-4 Adapter for Track B (meshmind-edge)."""

from __future__ import annotations

from typing import Any

from core.fs_acl import WriteAccessGate
from graph.workflow import compile_async_workflow
from profiles.edge_local import get_edge_profile
from rag.ingest import add_document
from run_cloud import build_initial_state
from tools.mcp_tavily import reset_seen_calls


def build_initial_payload(context: dict[str, Any]) -> dict[str, Any]:
    """Construct the initial MeshMindState from EdgeAnalyzer's runtime context."""
    inputs = context.get("inputs") or {}
    brief = str(inputs.get("brief") or inputs.get("prompt") or inputs.get("query") or "").strip()
    session_id = str(context.get("session_id") or context.get("run_id") or "edge-session")
    run_id = str(context.get("run_id") or session_id)
    trace_id = str(context.get("trace_id") or session_id)
    run_dir = str(context.get("run_dir") or "") or None

    state =  build_initial_state(
        user_request=brief,
        thread_id=session_id,
        run_id=run_id,
        trace_id=trace_id,
        run_dir=run_dir,
    )

    state["approve_trades"] = bool(inputs.get("approve_trades", False))
    return state


async def build_agent(context: dict[str, Any]) -> tuple[Any, Any]:
    """Build and compile the local EdgeAnalyzer MeshMind graph + async cleanup hook."""
    reset_seen_calls()
    profile = get_edge_profile(runtime_context=context)
    profile.ensure_directories()

    inputs = context.get("inputs") or {}
    extra_md = str(inputs.get("extra_kb_markdown") or "").strip()
    if extra_md:
        from rag.ingest import FastEmbedProvider

        acl_gate = WriteAccessGate.from_profile(profile)
        run_id = str(context.get("run_id") or "edge")
        raw_title = str(inputs.get("extra_kb_title") or "").strip()
        filename = raw_title if raw_title.endswith((".md", ".txt")) else f"{raw_title or f'inline_note_{run_id[:8]}'}.md"
        embedder = FastEmbedProvider(
            model_name=profile.embedding_model,
            cache_dir=profile.data_dir / "fastembed_cache",
        )
        add_document(
            extra_md.encode("utf-8"),
            filename,
            profile.kb_dir,
            profile.rag_db_path,
            acl_gate,
            embedder=embedder,
            chunk_size=profile.chunk_size_chars,
            chunk_overlap=profile.chunk_overlap_chars,
        )

    compiled, conn = await compile_async_workflow(profile)

    async def cleanup_agent(_ctx: dict[str, Any] | None = None) -> None:
        await conn.close()

    return compiled, cleanup_agent
