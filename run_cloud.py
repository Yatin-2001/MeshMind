"""CLI, Knowledge-Base Ingestion, and Web UI Runner for Track A — OpenRouter + Langfuse Cloud."""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from core.fs_acl import WriteAccessGate
from core.telemetry import format_telemetry_table
from graph.workflow import compile_workflow
from profiles.cloud_openrouter import build_langfuse_handler, get_cloud_profile
from rag.ingest import add_document, ensure_kb_indexed
from tools.mcp_tavily import reset_seen_calls

console = Console()


def build_initial_state(
    user_request: str,
    thread_id: str,
    *,
    run_id: str | None = None,
    trace_id: str | None = None,
    run_dir: str | None = None,
) -> dict[str, Any]:
    """Create the initial MeshMindState dictionary for a new Cloud thread."""
    return {
        "user_request": user_request,
        "thread_id": thread_id,
        "run_id": run_id or thread_id,
        "trace_id": trace_id or thread_id,
        "run_dir": run_dir,
        "research_queries": [],
        "kb_queries": [],
        "skill_calls": [],
        "plan_tasks": [],
        "research_findings": [],
        "knowledge_chunks": [],
        "skill_results": [],
        "pending_skill_actions": [],
        "context_stats": {},
        "comparative_analysis": "",
        "draft_report": "",
        "draft": "",
        "final_answer": "",
        "report_title": "",
        "verification_report": {},
        "revision_count": 0,
        "approval_decision": None,
        "proposed_actions": [],
        "executed_actions": [],
        "todos": [],
        "execution_log": [],
    }


def _print_step_event(node_name: str, payload: dict[str, Any]) -> None:
    if node_name == "supervisor_plan":
        console.print(
            f"[bold cyan]→ supervisor_plan[/bold cyan]: "
            f"research={payload.get('research_queries', [])} | "
            f"kb={payload.get('kb_queries', [])} | "
            f"skills={[s.get('skill_name') for s in payload.get('skill_calls', [])]}"
        )
    elif node_name == "research_agent":
        for f in payload.get("research_findings", []):
            console.print(
                f"  [green]↳ research_agent[/green] ({f.get('transport')}): "
                f"'{f.get('query')}' -> {len(f.get('sources', []))} sources"
            )
    elif node_name == "knowledge_agent":
        chunks = payload.get("knowledge_chunks", [])
        tags = [c.get("citation_tag") for c in chunks]
        console.print(
            f"  [blue]↳ knowledge_agent[/blue]: retrieved {len(chunks)} chunks {tags}"
        )
    elif node_name == "skill_agent":
        for sr in payload.get("skill_results", []):
            console.print(
                f"  [magenta]↳ skill_agent[/magenta] ({sr.get('skill_name')}): "
                f"{sr.get('summary')}"
            )
    elif node_name == "barrier_join":
        cs = payload.get("context_stats", {})
        console.print(
            f"[bold white]→ barrier_join[/bold white]: "
            f"kb={cs.get('kb_tokens', 0)}t | research={cs.get('research_tokens', 0)}t | skills={cs.get('skills_tokens', 0)}t"
        )
    elif node_name == "analysis_agent":
        console.print("[bold magenta]→ analysis_agent[/bold magenta]: comparative analysis complete.")
    elif node_name == "synthesis_and_verify_agent":
        vr = payload.get("verification_report", {})
        console.print(
            f"[bold yellow]→ synthesis_and_verify_agent[/bold yellow]: "
            f"title='{payload.get('report_title')}' | score={vr.get('score')}/10 | "
            f"valid_cites={len(vr.get('valid_citations', []))} | "
            f"hallucinated={len(vr.get('hallucinated_citations', []))}"
        )
    elif node_name == "action_agent":
        console.print("[bold green]→ action_agent[/bold green]: approved actions executed.")


def _prompt_hitl_decision(interrupt_payload: dict[str, Any]) -> dict[str, Any]:
    sim_banner = ""
    if interrupt_payload.get("used_simulated_data"):
        sim_banner = "\n[bold yellow]⚠ WARNING: This draft incorporates [SIMULATED] offline market/FX data.[/bold yellow]"

    actions = interrupt_payload.get("proposed_actions", [])
    action_lines = "\n".join(
        f"  [{i}] {a.get('label')} {'(STATE-CHANGING — explicit approval required)' if a.get('requires_explicit_approval') else ''}"
        for i, a in enumerate(actions, 1)
    )
    console.print(
        Panel(
            f"[bold]{interrupt_payload.get('report_title', 'MeshMind Report')}[/bold]{sim_banner}\n\n"
            f"{interrupt_payload.get('report_preview', '')}\n\n"
            f"[dim]Groundedness Score: {interrupt_payload.get('score')}/10 | "
            f"Hallucinated Citations: {interrupt_payload.get('hallucinated_citations', [])}[/dim]\n\n"
            f"[bold]Proposed Actions:[/bold]\n{action_lines}",
            title="Human-in-the-Loop Approval Gate (Cloud)",
            border_style="yellow",
        )
    )
    has_state_changing = any(a.get("requires_explicit_approval") for a in actions)
    choices = ["a", "s", "e", "r"] if has_state_changing else ["a", "e", "r"]
    prompt_label = (
        "Choose: [a]pprove safe deliverables, [s]approve ALL incl. state-changing trades, [e]dit title, [r]eject"
        if has_state_changing
        else "Choose: [a]pprove, [e]dit title, [r]eject"
    )
    choice = Prompt.ask(prompt_label, choices=choices, default="a")
    if choice == "r":
        return {"reject_all": True}
    if choice == "s":
        return {"approved_action_ids": [a["action_id"] for a in actions]}
    if choice == "e":
        new_title = Prompt.ask(
            "Enter updated report title",
            default=interrupt_payload.get("report_title", ""),
        )
        return {"approved": True, "edited_title": new_title.strip()}
    return {"approved": True}


def run_session(
    query: str | None,
    thread_id: str | None,
    *,
    supervisor_model: str | None = None,
    worker_model: str | None = None,
) -> None:
    profile = get_cloud_profile(
        supervisor_model_override=supervisor_model,
        worker_model_override=worker_model,
    )
    active_thread_id = thread_id or f"cloud-{uuid.uuid4().hex[:8]}"
    app, conn = compile_workflow(profile)
    reset_seen_calls()

    try:
        handler = build_langfuse_handler(profile, active_thread_id)
        config: dict[str, Any] = {
            "configurable": {"thread_id": active_thread_id},
            "recursion_limit": profile.recursion_limit,
        }
        if handler is not None:
            config["callbacks"] = [handler]

        console.print(
            f"[bold]MeshMind Cloud Runner[/bold] | thread_id=[cyan]{active_thread_id}[/cyan] | "
            f"model=[cyan]{profile.supervisor_model}[/cyan] | langfuse={'enabled' if handler else 'disabled'}"
        )

        if thread_id and not query:
            snapshot = app.get_state(config)
            if not snapshot.values:
                console.print(f"[red]No checkpoint found for thread_id={thread_id}[/red]")
                return
            if snapshot.next:
                console.print(f"[yellow]Resuming interrupted thread {thread_id}...[/yellow]")
                interrupt_data = snapshot.tasks[0].interrupts[0].value if snapshot.tasks else {}
                decision = _prompt_hitl_decision(interrupt_data)
                stream_input: Any = Command(resume=decision)
            else:
                console.print(f"[green]Thread {thread_id} already completed.[/green]")
                console.print(format_telemetry_table(snapshot.values.get("execution_log", []), "cloud"))
                return
        else:
            if not query:
                query = Prompt.ask("[bold cyan]Enter your request for MeshMind[/bold cyan]").strip()
                if not query:
                    console.print("[yellow]Empty request. Exiting.[/yellow]")
                    return
            stream_input = build_initial_state(query, active_thread_id)

        try:
            while True:
                interrupted_payload = None
                for event in app.stream(stream_input, config=config, stream_mode="updates"):
                    for node_name, payload in event.items():
                        if node_name == "__interrupt__":
                            interrupted_payload = payload[0].value if payload else {}
                        elif isinstance(payload, dict):
                            _print_step_event(node_name, payload)

                if interrupted_payload is not None:
                    decision = _prompt_hitl_decision(interrupted_payload)
                    stream_input = Command(resume=decision)
                    continue
                break
        except GraphRecursionError:
            console.print(
                f"[bold red]Recursion limit ({profile.recursion_limit}) reached — degrading gracefully.[/bold red]"
            )

        final_state = app.get_state(config).values
        console.print(format_telemetry_table(final_state.get("execution_log", []), "cloud"))

        executed = final_state.get("executed_actions", [])
        if executed:
            console.print("\n[bold green]Generated Deliverables:[/bold green]")
            for item in executed:
                console.print(f"  • {item.get('type')}: [underline]{item.get('path', item)}[/underline]")
        else:
            console.print("\n[yellow]No actions executed (rejected or skipped at approval gate).[/yellow]")
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MeshMind Cloud Runner (OpenRouter + Langfuse Cloud + Web Chat UI)"
    )
    parser.add_argument("--query", "-q", type=str, default=None, help="User request to run.")
    parser.add_argument("--thread-id", "-t", type=str, default=None, help="Existing thread_id to resume.")
    parser.add_argument("--supervisor-model", type=str, default=None, help="Override OpenRouter supervisor model.")
    parser.add_argument("--worker-model", type=str, default=None, help="Override OpenRouter worker model.")
    parser.add_argument("--add-doc", type=str, default=None, help="Path to .md/.txt/.pdf file to ingest into KB.")
    parser.add_argument("--ingest-only", action="store_true", help="Run KB ingestion and exit.")
    parser.add_argument("--ui", action="store_true", help="Launch Web Chat, HITL & KB Upload UI.")
    parser.add_argument("--port", type=int, default=8090, help="Port for --ui FastAPI server (default: 8090).")
    args = parser.parse_args()

    if args.ui:
        import uvicorn  # type: ignore[import-not-found]

        console.print(f"[bold cyan]Launching MeshMind Cloud Web UI at http://127.0.0.1:{args.port}[/bold cyan]")
        uvicorn.run("ui.server:app", host="127.0.0.1", port=args.port, reload=False)
        return

    if args.add_doc or args.ingest_only:
        profile = get_cloud_profile(require_api_key=False)
        profile.ensure_directories()
        acl_gate = WriteAccessGate.from_profile(profile)
        if args.add_doc:
            src = Path(args.add_doc).resolve()
            res = add_document(
                src,
                src.name,
                profile.kb_dir,
                profile.rag_db_path,
                acl_gate,
                chunk_size=profile.chunk_size_chars,
                chunk_overlap=profile.chunk_overlap_chars,
            )
            console.print(f"[green]KB Document {res['status']}:[/green] {res}")
        if args.ingest_only:
            stats = ensure_kb_indexed(profile)
            console.print(f"[cyan]KB Sync Complete:[/cyan] {stats}")
            if not args.query and not args.thread_id:
                return

    if args.query or args.thread_id:
        run_session(
            args.query,
            args.thread_id,
            supervisor_model=args.supervisor_model,
            worker_model=args.worker_model,
        )
        return

    console.print(
        Panel(
            "Interactive Mode (OpenRouter + Langfuse Cloud)\n"
            "Type your research/productivity request, or type 'exit' to quit.",
            title="MeshMind Cloud",
            border_style="cyan",
        )
    )
    while True:
        user_input = Prompt.ask("\n[bold cyan]MeshMind >[/bold cyan]").strip()
        if not user_input or user_input.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye.[/dim]")
            break
        run_session(
            query=user_input,
            thread_id=None,
            supervisor_model=args.supervisor_model,
            worker_model=args.worker_model,
        )


if __name__ == "__main__":
    main()
