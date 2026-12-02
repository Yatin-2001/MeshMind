"""Automated evaluation suite for MeshMind (Recall@K, MRR, Citation Integrity, Faithfulness, Latency)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command
from rich.console import Console
from rich.table import Table

from core.fs_acl import WriteAccessGate
from graph.citation_audit import audit_citations
from graph.nodes import invoke_structured
from graph.state import GroundednessCritique
from graph.workflow import compile_workflow
from profiles.base import ProfileConfig
from profiles.cloud_openrouter import get_cloud_profile
from rag.ingest import ensure_kb_indexed
from rag.retriever import HybridRetriever
from run_cloud import build_initial_state
from tools.mcp_tavily import reset_seen_calls

console = Console()


def _compute_recall_and_mrr(
    retrieved_doc_ids: list[str], expected_doc_ids: list[str]
) -> tuple[float, float]:
    expected = set(expected_doc_ids)
    if not expected:
        return 1.0, 1.0
    hits = expected.intersection(retrieved_doc_ids)
    recall = len(hits) / len(expected)
    mrr = 0.0
    for idx, did in enumerate(retrieved_doc_ids, start=1):
        if did in expected:
            mrr = 1.0 / idx
            break
    return recall, mrr


def run_evaluation(
    profile: ProfileConfig,
    dataset_path: Path = Path("evals/dataset.json"),
    run_e2e: bool = True,
) -> dict[str, Any]:
    """Run retrieval + optional end-to-end graph evaluation and write outputs/eval_report.md."""
    profile.ensure_directories()
    acl_gate = WriteAccessGate.from_profile(profile)
    ensure_kb_indexed(profile)
    retriever = HybridRetriever(profile=profile)
    items = json.loads(dataset_path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    app, conn = compile_workflow(profile) if run_e2e else (None, None)

    try:
        for item in items:
            q = item["query"]
            t0 = time.perf_counter()
            chunks = retriever.search(q)
            ret_latency = time.perf_counter() - t0
            recall, mrr = _compute_recall_and_mrr(
                [c.doc_id for c in chunks], item["expected_doc_ids"]
            )

            cite_integrity = None
            faith_score = None
            e2e_latency = None
            total_tokens = 0

            if run_e2e and app is not None:
                reset_seen_calls()
                tid = f"eval-{item['id']}-{uuid.uuid4().hex[:6]}"
                cfg = {
                    "configurable": {"thread_id": tid},
                    "recursion_limit": profile.recursion_limit,
                }
                e2e_start = time.perf_counter()
                state_in = build_initial_state(q, tid)

                for _ in app.stream(state_in, config=cfg, stream_mode="updates"):
                    pass
                app.invoke(Command(resume={"reject_all": True}), config=cfg)
                e2e_latency = time.perf_counter() - e2e_start

                final_state = app.get_state(cfg).values
                report = final_state.get("draft_report", "")
                audit = audit_citations(
                    report,
                    final_state.get("research_findings", []),
                    final_state.get("knowledge_chunks", []),
                    final_state.get("skill_results", []),
                )
                cite_integrity = audit["citation_integrity_rate"]
                total_tokens = sum(
                    int(e.get("prompt_tokens", 0)) + int(e.get("completion_tokens", 0))
                    for e in final_state.get("execution_log", [])
                )

                verdict, _ = invoke_structured(
                    profile=profile,
                    role="synthesis",
                    schema_cls=GroundednessCritique,
                    messages=[
                        ("system", "Rate groundedness (1-10) of the report against expected facts."),
                        ("user", f"Expected facts: {item['expected_facts']}\n\nReport:\n{report[:3000]}"),
                    ],
                    session_id=tid,
                    node_name="eval_judge",
                )
                faith_score = verdict.score

            results.append(
                {
                    "id": item["id"],
                    "query": q,
                    "recall_at_k": round(recall, 3),
                    "mrr": round(mrr, 3),
                    "retrieval_latency_s": round(ret_latency, 3),
                    "citation_integrity": round(cite_integrity, 3) if cite_integrity is not None else None,
                    "groundedness_1_to_10": faith_score,
                    "e2e_latency_s": round(e2e_latency, 3) if e2e_latency is not None else None,
                    "total_tokens": total_tokens,
                }
            )
    finally:
        if conn is not None:
            conn.close()

    avg_recall = sum(r["recall_at_k"] for r in results) / max(1, len(results))
    avg_mrr = sum(r["mrr"] for r in results) / max(1, len(results))

    summary = {
        "profile": profile.name,
        "rag_top_k": profile.rag_top_k,
        "avg_recall_at_k": round(avg_recall, 3),
        "avg_mrr": round(avg_mrr, 3),
        "results": results,
    }

    acl_gate.write_text(
        "telemetry_logger",
        profile.output_dir / "eval_report.json",
        json.dumps(summary, indent=2),
    )

    md_lines = [
        f"# MeshMind Evaluation Report ({profile.name})",
        "",
        f"- **RAG Top-K**: {profile.rag_top_k}",
        f"- **Average Recall@K**: {avg_recall:.3f}",
        f"- **Average MRR**: {avg_mrr:.3f}",
        "",
        "| ID | Recall@K | MRR | Ret Latency (s) | Citation Integrity | Groundedness (1-10) | E2E Latency (s) | Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['id']} | {r['recall_at_k']} | {r['mrr']} | {r['retrieval_latency_s']} | "
            f"{r['citation_integrity'] if r['citation_integrity'] is not None else '-'} | "
            f"{r['groundedness_1_to_10'] if r['groundedness_1_to_10'] is not None else '-'} | "
            f"{r['e2e_latency_s'] if r['e2e_latency_s'] is not None else '-'} | {r['total_tokens']} |"
        )

    acl_gate.write_text(
        "telemetry_logger",
        profile.output_dir / "eval_report.md",
        "\n".join(md_lines) + "\n",
    )
    return summary


if __name__ == "__main__":
    cloud_profile = get_cloud_profile()
    report = run_evaluation(cloud_profile, run_e2e=True)
    table = Table(title=f"MeshMind Eval Summary ({cloud_profile.name})")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Average Recall@K", str(report["avg_recall_at_k"]))
    table.add_row("Average MRR", str(report["avg_mrr"]))
    console.print(table)
    console.print("Saved outputs/eval_report.md and outputs/eval_report.json")
