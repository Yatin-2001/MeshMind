"""Full Dual-Track (Cloud + Edge) Compiled-Graph E2E Verification Script (100% Offline)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from langgraph.types import Command

from graph.workflow import compile_async_workflow
from profiles.base import ProfileConfig
from run_cloud import build_initial_state
from tests.fakes import DeterministicFakeEmbedder, FakeStructuredChatModel, fake_tavily_search
from tools.mcp_tavily import reset_seen_calls
from unittest.mock import patch


async def _run_track_e2e(track: str, base_tmp: Path) -> None:
    kb_dir = base_tmp / track / "knowledge_base"
    data_dir = base_tmp / track / "data"
    out_dir = base_tmp / track / "outputs"
    run_dir = base_tmp / track / "edge_run_dir"
    kb_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    (kb_dir / "edge_analyzer_architecture.md").write_text(
        "# EdgeAnalyzer Architecture\n\n"
        "Desktop Supernode: RTX 3060 6 GB VRAM, n_ctx=8192.\n"
        "Mobile Worker: OnePlus 15 12 GB unified RAM, n_ctx=4096.\n",
        encoding="utf-8",
    )

    is_edge = track == "edge"
    profile = ProfileConfig(
        name=f"e2e_{track}",
        track_name="edge" if is_edge else "cloud",
        base_url="http://127.0.0.1:8080/v1" if is_edge else "https://openrouter.ai/api/v1",
        api_key="test-key",
        supervisor_model="mesh/supervisor" if is_edge else "openai/gpt-4o-mini",
        worker_model="mesh/worker" if is_edge else "openai/gpt-4o-mini",
        analysis_model="mesh/supervisor" if is_edge else "openai/gpt-4o-mini",
        synthesis_model="mesh/supervisor" if is_edge else "openai/gpt-4o-mini",
        rerank_model="mesh/worker" if is_edge else "openai/gpt-4o-mini",
        max_research_queries=1 if is_edge else 3,
        max_kb_queries=1 if is_edge else 3,
        max_skill_calls=1 if is_edge else 3,
        rag_top_k=3 if is_edge else 6,
        rag_enable_llm_rerank=not is_edge,
        category_char_caps={"kb": 2200, "research": 2200, "skills": 1000}
        if is_edge
        else {"kb": 12000, "research": 12000, "skills": 6000},
        max_tokens_per_turn=2200 if is_edge else None,
        total_token_ceiling=14000 if is_edge else 150000,
        max_revisions=1 if is_edge else 2,
        groundedness_threshold=6 if is_edge else 7,
        recursion_limit=18 if is_edge else 40,
        skill_catalog_mode="terse" if is_edge else "full",
        prompt_style="terse" if is_edge else "verbose",
        concise_prompts=is_edge,
        telemetry_mode="jsonl_only" if is_edge else "langfuse_cloud_and_jsonl",
        langfuse_enabled=False,
        kb_dir=kb_dir,
        data_dir=data_dir,
        output_dir=out_dir,
        run_dir=run_dir if is_edge else None,
    )

    embedder = DeterministicFakeEmbedder()
    fake_model = FakeStructuredChatModel(
        judge_scores=[4, 9],
        wrap_json_in_fences=is_edge,
    )

    reset_seen_calls()
    graph, conn = await compile_async_workflow(
        profile,
        embedder=embedder,
        llm_factory=lambda *a, **kw: fake_model,
        search_fn=fake_tavily_search,
    )

    try:
        thread_id = f"e2e-{track}-001"
        cfg: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": profile.recursion_limit,
        }
        initial = build_initial_state(
            "Analyze EdgeAnalyzer architecture and check NVDA stock",
            thread_id,
            run_dir=str(run_dir) if is_edge else None,
        )

        interrupt_val = None
        async for chunk in graph.astream(initial, config=cfg, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupt_val = chunk["__interrupt__"][0].value

        assert interrupt_val is not None, f"[{track}] Expected HITL interrupt pause!"
        assert interrupt_val["kind"] == "hitl_approval"
        assert interrupt_val["used_simulated_data"] is True

        async for _ in graph.astream(
            Command(resume={"approved": True}),
            config=cfg,
            stream_mode="updates",
        ):
            pass

        final_state = await graph.aget_state(cfg)
        vals = final_state.values
        assert vals["revision_count"] == 2, f"[{track}] Expected 1 revision loop (2 total passes)"
        assert len(vals["executed_actions"]) == 3, f"[{track}] Expected 3 approved deliverables"
        for act in vals["executed_actions"]:
            assert Path(act["path"]).is_file(), f"Missing deliverable: {act}"

        if is_edge:
            assert (run_dir / "final_report.md").is_file()
            assert (run_dir / "tasks.json").is_file()
            assert (run_dir / "reminder_ics.txt").is_file()

        assert profile.telemetry_jsonl_path.is_file(), "Missing outputs/telemetry.jsonl"
        lines = [
            json.loads(line)
            for line in profile.telemetry_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) >= 8
        assert all(rec["track"] == track for rec in lines)
        print(f"[PASS] Track '{track}' E2E compiled-graph verification succeeded ({len(lines)} telemetry records).")
    finally:
        await conn.close()


async def main() -> None:
    with patch("urllib.request.urlopen", side_effect=OSError("offline e2e mode")):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            await _run_track_e2e("cloud", root)
            await _run_track_e2e("edge", root)


if __name__ == "__main__":
    asyncio.run(main())
