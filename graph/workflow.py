"""Compiled LangGraph StateGraph with SqliteSaver / AsyncSqliteSaver and RetryPolicy."""

from __future__ import annotations

import sqlite3
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from core.sqlite_factory import open_async_sqlite, open_sqlite
from graph.nodes import build_nodes
from graph.state import MeshMindState
from profiles.base import ProfileConfig, build_chat_model
from rag.ingest import Embedder
from skills import SkillRegistry
from tools.mcp_tavily import search_tavily


def build_state_graph(
    profile: ProfileConfig,
    *,
    skill_registry: SkillRegistry | None = None,
    embedder: Embedder | None = None,
    llm_factory: Callable[..., Any] = build_chat_model,
    search_fn: Callable[[str, ProfileConfig], tuple[list[dict[str, Any]], str]] = search_tavily,
) -> StateGraph:
    """Assemble the uncompiled MeshMind StateGraph with parallel Send() and RetryPolicy."""
    profile.ensure_directories()
    nodes = build_nodes(
        profile,
        skill_registry=skill_registry,
        embedder=embedder,
        llm_factory=llm_factory,
        search_fn=search_fn,
    )

    builder = StateGraph(MeshMindState)
    worker_retry = RetryPolicy(max_attempts=2, initial_interval=1.0, backoff_factor=2.0)

    builder.add_node("ensure_kb_indexed", nodes["ensure_kb_indexed"])
    builder.add_node("supervisor_plan", nodes["supervisor_plan"])
    builder.add_node("research_agent", nodes["research_agent"], retry_policy=worker_retry)
    builder.add_node("knowledge_agent", nodes["knowledge_agent"], retry_policy=worker_retry)
    builder.add_node("skill_agent", nodes["skill_agent"], retry_policy=worker_retry)
    builder.add_node("barrier_join", nodes["barrier_join"])
    builder.add_node("analysis_agent", nodes["analysis_agent"])
    builder.add_node("synthesis_and_verify_agent", nodes["synthesis_and_verify_agent"])
    builder.add_node("human_approval_gate", nodes["human_approval_gate"])
    builder.add_node("action_agent", nodes["action_agent"])

    builder.add_edge(START, "ensure_kb_indexed")
    builder.add_edge("ensure_kb_indexed", "supervisor_plan")

    builder.add_conditional_edges(
        "supervisor_plan",
        nodes["fan_out_branches"],
        ["research_agent", "knowledge_agent", "skill_agent"],
    )

    builder.add_edge("research_agent", "barrier_join")
    builder.add_edge("knowledge_agent", "barrier_join")
    builder.add_edge("skill_agent", "barrier_join")
    builder.add_edge("barrier_join", "analysis_agent")
    builder.add_edge("analysis_agent", "synthesis_and_verify_agent")

    builder.add_conditional_edges(
        "synthesis_and_verify_agent",
        nodes["route_after_verification"],
        {
            "supervisor_plan": "supervisor_plan",
            "human_approval_gate": "human_approval_gate",
        },
    )

    builder.add_conditional_edges(
        "human_approval_gate",
        nodes["route_after_hitl"],
        {
            "action_agent": "action_agent",
            "supervisor_plan": "supervisor_plan",
            END: END,
        },
    )

    builder.add_edge("action_agent", END)
    return builder


def compile_workflow(
    profile: ProfileConfig,
    *,
    skill_registry: SkillRegistry | None = None,
    embedder: Embedder | None = None,
    llm_factory: Callable[..., Any] = build_chat_model,
    search_fn: Callable[[str, ProfileConfig], tuple[list[dict[str, Any]], str]] = search_tavily,
) -> tuple[Any, sqlite3.Connection]:
    """Compile the StateGraph with a synchronous SqliteSaver checkpointer."""
    from langgraph.checkpoint.sqlite import SqliteSaver  # type: ignore[import-not-found]

    builder = build_state_graph(
        profile,
        skill_registry=skill_registry,
        embedder=embedder,
        llm_factory=llm_factory,
        search_fn=search_fn,
    )
    conn = open_sqlite(profile.checkpoints_db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    compiled = builder.compile(checkpointer=checkpointer)
    return compiled, conn


async def compile_async_workflow(
    profile: ProfileConfig,
    *,
    skill_registry: SkillRegistry | None = None,
    embedder: Embedder | None = None,
    llm_factory: Callable[..., Any] = build_chat_model,
    search_fn: Callable[[str, ProfileConfig], tuple[list[dict[str, Any]], str]] = search_tavily,
) -> tuple[Any, Any]:
    """Compile the StateGraph with AsyncSqliteSaver for edge_runner.py astream() and FastAPI SSE."""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # type: ignore[import-not-found]

    builder = build_state_graph(
        profile,
        skill_registry=skill_registry,
        embedder=embedder,
        llm_factory=llm_factory,
        search_fn=search_fn,
    )
    conn = await open_async_sqlite(profile.checkpoints_db_path)
    checkpointer = AsyncSqliteSaver(conn)
    await checkpointer.setup()
    compiled = builder.compile(checkpointer=checkpointer)
    return compiled, conn
