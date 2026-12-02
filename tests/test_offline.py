"""100% Offline Guardrail, RAG, Skills, ACL, EdgeAdapter, and Web UI Test Suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from core.fs_acl import WriteAccessDeniedError, WriteAccessGate
from core.token_budget import TurnTokenBudgetExceeded, assert_turn_budget, truncate_with_marker
from edge_adapter import build_initial_payload as build_edge_initial_payload
from graph.approval import build_approval_interrupt_payload, parse_approval_resume
from graph.citation_audit import audit_citations
from graph.nodes import invoke_structured
from graph.plan_hardening import harden_execution_plan
from graph.state import ExecutionPlan, SkillCallItem
from profiles.base import ProfileConfig, build_chat_model
from profiles.edge_local import get_edge_profile
from rag.ingest import add_document, delete_document, ensure_kb_indexed, list_documents
from rag.retriever import HybridRetriever
from skills import (
    BaseSkill,
    DuplicateSkillError,
    SkillResult,
    get_default_skill_registry,
)
from tests.fakes import DeterministicFakeEmbedder, FakeStructuredChatModel, fake_tavily_search
from ui.server import create_app
from unittest.mock import patch


class _DummyDuplicateSkill(BaseSkill):
    name = "stock_price"
    mode = "read_only"

    def execute_read(self, query: str, *, acl_gate: WriteAccessGate, profile: ProfileConfig) -> SkillResult:
        return SkillResult(skill_name=self.name, status="ok", summary="dup")


class TestMeshMindGuardrailsOffline(unittest.TestCase):
    def setUp(self) -> None:
        self._net_patcher = patch(
            "urllib.request.urlopen", side_effect=OSError("offline test mode")
        )
        self._net_patcher.start()

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.kb_dir = self.root / "knowledge_base"
        self.data_dir = self.root / "data"
        self.out_dir = self.root / "outputs"
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        (self.kb_dir / "edge_analyzer_architecture.md").write_text(
            "# EdgeAnalyzer Architecture\n\n"
            "The Desktop Supernode uses an RTX 3060 with 6 GB VRAM and n_ctx=8192.\n"
            "The Mobile Worker runs on OnePlus 15 with 12 GB unified RAM and n_ctx=4096.\n",
            encoding="utf-8",
        )
        self.embedder = DeterministicFakeEmbedder()
        self.profile = ProfileConfig(
            name="test_edge",
            track_name="edge",
            base_url="http://127.0.0.1:8080/v1",
            api_key="edge-local-key",
            supervisor_model="mesh/supervisor",
            worker_model="mesh/worker",
            analysis_model="mesh/supervisor",
            synthesis_model="mesh/supervisor",
            rerank_model="mesh/worker",
            max_research_queries=1,
            max_kb_queries=1,
            max_skill_calls=1,
            rag_top_k=3,
            rag_enable_llm_rerank=False,
            category_char_caps={"kb": 120, "research": 120, "skills": 80},
            max_tokens_per_turn=2200,
            total_token_ceiling=500,
            concise_prompts=True,
            prompt_style="terse",
            skill_catalog_mode="terse",
            telemetry_mode="jsonl_only",
            langfuse_enabled=False,
            kb_dir=self.kb_dir,
            data_dir=self.data_dir,
            output_dir=self.out_dir,
        )
        self.profile.ensure_directories()
        self.acl_gate = WriteAccessGate.from_profile(self.profile)

    def tearDown(self) -> None:
        self._net_patcher.stop()
        self.tmp.cleanup()

    def test_rag_incremental_sync_upload_and_traversal_block(self) -> None:
        s1 = ensure_kb_indexed(self.profile, embedder=self.embedder)
        self.assertEqual(s1["indexed"], 1)
        s2 = ensure_kb_indexed(self.profile, embedder=self.embedder)
        self.assertEqual(s2["skipped"], 1)

        up = add_document(
            b"# Custom Note\n\nPrefix caching avoids re-evaluating shared system prompts.",
            "prefix_notes.md",
            self.kb_dir,
            self.profile.rag_db_path,
            self.acl_gate,
            embedder=self.embedder,
        )
        self.assertEqual(up["status"], "indexed")
        self.assertGreaterEqual(up["chunk_count"], 1)

        docs = list_documents(self.profile.rag_db_path)
        self.assertEqual(len(docs), 2)

        with self.assertRaises(WriteAccessDeniedError):
            add_document(
                b"evil",
                "../escape.md",
                self.kb_dir,
                self.profile.rag_db_path,
                self.acl_gate,
                embedder=self.embedder,
            )

        retriever = HybridRetriever(self.profile, embedder=self.embedder)
        hits = retriever.search("Prefix caching system prompts")
        self.assertTrue(any(h.doc_id == "prefix_notes" for h in hits))

        self.assertTrue(
            delete_document("prefix_notes", self.kb_dir, self.profile.rag_db_path, self.acl_gate)
        )
        self.assertEqual(len(list_documents(self.profile.rag_db_path)), 1)

    def test_plan_hardening_dedup_caps_and_unknown_skills(self) -> None:
        registry = get_default_skill_registry()
        bad_plan = ExecutionPlan(
            research_queries=["EdgeAnalyzer routing", "EdgeAnalyzer routing!", "Second query"],
            kb_queries=["RTX 3060 VRAM", "RTX 3060 VRAM?", "Second KB"],
            skill_calls=[
                SkillCallItem(skill_name="hallucinated_skill", skill_input="x"),
                SkillCallItem(skill_name="stock_price", skill_input="NVDA"),
                SkillCallItem(skill_name="currency_conversion", skill_input="100 USD to INR"),
            ],
        )
        hardened = harden_execution_plan(
            bad_plan,
            user_request="Compare EdgeAnalyzer",
            thread_id="t-123",
            profile=self.profile,
            registry=registry,
        )
        self.assertEqual(len(hardened.research_queries), 1)
        self.assertEqual(len(hardened.kb_queries), 1)
        self.assertEqual(len(hardened.skill_calls), 1)
        self.assertEqual(hardened.skill_calls[0]["skill_name"], "stock_price")
        self.assertTrue(any("hallucinated_skill" in w for w in hardened.warnings))

        empty_hardened = harden_execution_plan(
            ExecutionPlan(),
            user_request="Fallback query",
            thread_id="t-123",
            profile=self.profile,
            registry=registry,
        )
        self.assertEqual(empty_hardened.kb_queries, ["Fallback query"])

    def test_token_budget_truncation_and_strict_ceiling(self) -> None:
        trimmed, was_trunc = truncate_with_marker("A" * 500, max_chars=80)
        self.assertTrue(was_trunc)
        self.assertTrue(trimmed.endswith("...[truncated]"))
        self.assertLessEqual(len(trimmed), 80)

        huge_prompt = "token " * 3000
        with self.assertRaises(TurnTokenBudgetExceeded):
            assert_turn_budget(huge_prompt, self.profile, "test_node", strict=True)

        auto_trimmed, est, trimmed_flag = assert_turn_budget(
            huge_prompt, self.profile, "test_node", strict=False
        )
        self.assertTrue(trimmed_flag)
        self.assertLessEqual(est, self.profile.max_tokens_per_turn or 2200)
        self.assertIn("[budget_trimmed]", auto_trimmed)

    def test_deterministic_citation_audit(self) -> None:
        report = (
            "Valid claim [EdgeAnalyzer Architecture | edge_analyzer_architecture#c0] "
            "and https://example.org/ok plus fake [Ghost | ghost#c9] https://bad.example/nope."
        )
        audit = audit_citations(
            report,
            research_findings=[{"sources": [{"url": "https://example.org/ok"}]}],
            knowledge_chunks=[{"chunk_id": "edge_analyzer_architecture#c0"}],
            skill_results=[{"simulated": True}],
        )
        self.assertIn("edge_analyzer_architecture#c0", audit["valid_citations"])
        self.assertIn("https://example.org/ok", audit["valid_citations"])
        self.assertIn("ghost#c9", audit["hallucinated_citations"])
        self.assertIn("https://bad.example/nope", audit["hallucinated_citations"])
        self.assertTrue(audit["used_simulated_data"])

    def test_fail_closed_granular_approval_gate(self) -> None:
        proposed = [
            {
                "action_id": "act_save_vault",
                "type": "save_vault",
                "label": "Save report",
                "requires_explicit_approval": False,
                "payload": {"title": "Orig"},
            },
            {
                "action_id": "trade_123",
                "type": "skill:paper_trading",
                "skill": "paper_trading",
                "label": "BUY 5 AAPL",
                "requires_explicit_approval": True,
                "payload": {"order_id": "trade_123"},
            },
        ]

        bad_res = parse_approval_resume("invalid-string", proposed)
        self.assertTrue(bad_res["rejected"])
        self.assertEqual(bad_res["approved_action_ids"], [])

        coarse_res = parse_approval_resume({"approved": True}, proposed)
        self.assertEqual(coarse_res["approved_action_ids"], ["act_save_vault"])
        self.assertNotIn("trade_123", coarse_res["approved_action_ids"])

        explicit_res = parse_approval_resume(
            {"approved_action_ids": ["act_save_vault", "trade_123"], "edited_title": "Edited"},
            proposed,
        )
        self.assertEqual(explicit_res["approved_action_ids"], ["act_save_vault", "trade_123"])
        self.assertEqual(explicit_res["edited_title"], "Edited")

    def test_skills_and_paper_trading_ledger_accounting(self) -> None:
        registry = get_default_skill_registry()
        with self.assertRaises(DuplicateSkillError):
            registry.register(_DummyDuplicateSkill())

        terse = registry.render_catalog("terse")
        full = registry.render_catalog("full")
        self.assertLess(len(terse), len(full))

        q_res = registry.run_skill(
            "stock_price",
            "BUY NVDA STOCK PRICE IN USD FOR AI",
            acl_gate=self.acl_gate,
            profile=self.profile,
        )
        self.assertEqual(q_res.status, "ok")
        self.assertEqual([q["ticker"] for q in q_res.data["quotes"]], ["NVDA"])
        self.assertTrue(q_res.simulated)
        self.assertIn("[SIMULATED]", q_res.summary)

        fx_res = registry.run_skill(
            "currency_conversion",
            "100 USD to INR",
            acl_gate=self.acl_gate,
            profile=self.profile,
        )
        self.assertEqual(fx_res.status, "ok")
        self.assertEqual(len(fx_res.summary.splitlines()), 1)
        self.assertTrue(fx_res.simulated)
        self.assertIn("8,450.00 INR", fx_res.summary)

        buy1 = registry.run_skill(
            "paper_trading", "BUY 10 AAPL", acl_gate=self.acl_gate, profile=self.profile
        )
        self.assertEqual(buy1.status, "ok")
        self.assertEqual(len(buy1.proposed_actions), 1)
        act1 = buy1.proposed_actions[0].to_dict()

        fill1 = registry.execute_approved_action(
            act1, acl_gate=self.acl_gate, profile=self.profile, thread_id="t-1"
        )
        self.assertEqual(fill1["status"], "filled")
        dup1 = registry.execute_approved_action(
            act1, acl_gate=self.acl_gate, profile=self.profile, thread_id="t-1"
        )
        self.assertEqual(dup1["status"], "already_filled")
        self.assertTrue(dup1["duplicate_prevented"])

        act2 = {
            "action_id": "ord_buy_2",
            "skill": "paper_trading",
            "payload": {
                "order_id": "ord_buy_2",
                "side": "BUY",
                "ticker": "AAPL",
                "quantity": 10,
                "fill_price": 249.80,
                "price_is_simulated": True,
            },
        }
        registry.execute_approved_action(
            act2, acl_gate=self.acl_gate, profile=self.profile, thread_id="t-1"
        )
        port_after_buys = registry.run_skill(
            "paper_trading", "PORTFOLIO", acl_gate=self.acl_gate, profile=self.profile
        )
        pos_aapl = port_after_buys.data["positions"][0]
        self.assertEqual(pos_aapl["quantity"], 20)
        self.assertAlmostEqual(pos_aapl["avg_cost"], 239.80, places=2)

        act_sell = {
            "action_id": "ord_sell_1",
            "skill": "paper_trading",
            "payload": {
                "order_id": "ord_sell_1",
                "side": "SELL",
                "ticker": "AAPL",
                "quantity": 5,
                "fill_price": 259.80,
                "price_is_simulated": True,
            },
        }
        sell_receipt = registry.execute_approved_action(
            act_sell, acl_gate=self.acl_gate, profile=self.profile, thread_id="t-1"
        )
        self.assertAlmostEqual(sell_receipt["realized_pnl"], 100.00, places=2)

        oversell = registry.run_skill(
            "paper_trading", "SELL 999 AAPL", acl_gate=self.acl_gate, profile=self.profile
        )
        self.assertEqual(oversell.status, "error")

    def test_write_access_control_gate(self) -> None:
        ok_path = self.acl_gate.write_text(
            "action_executor", self.out_dir / "vault" / "ok.md", "hello"
        )
        self.assertTrue(ok_path.is_file())

        with self.assertRaises(WriteAccessDeniedError):
            self.acl_gate.write_text(
                "skill:paper_trading", self.out_dir / "vault" / "hack.md", "nope"
            )

        with self.assertRaises(WriteAccessDeniedError):
            self.acl_gate.write_text(
                "skill:paper_trading",
                self.data_dir / "skills" / "paper_trading" / ".." / ".." / "escape.txt",
                "nope",
            )

    def test_edge_profile_headers_and_structured_json_repair(self) -> None:
        run_dir = self.root / "edge_run_42"
        ctx = {
            "run_id": "run_42",
            "session_id": "sess_42",
            "trace_id": "trace_42",
            "run_dir": run_dir,
            "mesh_base_url": "http://192.168.1.99:8080/v1",
            "mesh_api_key": "ephemeral-run-token",
            "inputs": {"brief": "Analyze mesh", "routing_mode": "hybrid"},
        }
        edge_prof = get_edge_profile(runtime_context=ctx)
        self.assertEqual(edge_prof.base_url, "http://192.168.1.99:8080/v1")
        self.assertEqual(edge_prof.api_key, "ephemeral-run-token")
        self.assertEqual(edge_prof.supervisor_model, "mesh/supervisor")
        self.assertEqual(edge_prof.worker_model, "mesh/worker")

        chat_llm = build_chat_model(
            edge_prof,
            "worker",
            requires_structured_output=True,
            session_id="sess_42",
            trace_id="trace_42",
            run_id="run_42",
        )
        self.assertFalse(chat_llm.use_responses_api)
        hdrs = chat_llm.default_headers or {}
        self.assertEqual(hdrs.get("x-edge-privacy"), "local_only")
        self.assertEqual(hdrs.get("x-edge-agent-role"), "worker")
        self.assertEqual(hdrs.get("x-edge-session-id"), "sess_42")
        self.assertEqual(hdrs.get("x-edge-trace-id"), "trace_42")
        self.assertEqual(hdrs.get("x-edge-run-id"), "run_42")
        self.assertEqual(hdrs.get("x-edge-requires-structured-output"), "true")

        fake_local = FakeStructuredChatModel(wrap_json_in_fences=True)
        plan, _ = invoke_structured(
            profile=edge_prof,
            role="supervisor",
            schema_cls=ExecutionPlan,
            messages=[("system", "Plan"), ("user", "Check NVDA")],
            session_id="sess_42",
            trace_id="trace_42",
            run_id="run_42",
            llm_factory=lambda *a, **kw: fake_local,
        )
        self.assertIsInstance(plan, ExecutionPlan)
        self.assertEqual(plan.skill_calls[0].skill_name, "stock_price")

        init_payload = build_edge_initial_payload(ctx)
        self.assertEqual(init_payload["user_request"], "Analyze mesh")
        self.assertEqual(init_payload["run_dir"], str(run_dir))

        int_payload = build_approval_interrupt_payload(
            {
                "draft_report": "# Report",
                "report_title": "Report",
                "verification_report": {"score": 9, "used_simulated_data": False, "hallucinated_citations": []},
                "proposed_actions": [{"action_id": "a1", "label": "Save report"}],
            }
        )
        self.assertEqual(int_payload["kind"], "hitl_approval")
        self.assertIn("tasks", int_payload)
        self.assertIn("message", int_payload)

    def test_web_ui_kb_and_chat_endpoints(self) -> None:
        fake_llm = FakeStructuredChatModel()
        app = create_app(
            profile_factory=lambda: self.profile,
            embedder=self.embedder,
            llm_factory=lambda *a, **kw: fake_llm,
            search_fn=fake_tavily_search,
        )
        with TestClient(app) as client:
            up_res = client.post(
                "/api/kb/upload",
                files={"file": ("api_note.md", b"# API Note\n\nFastAPI SSE test.", "text/markdown")},
            )
            self.assertEqual(up_res.status_code, 200)
            self.assertEqual(up_res.json()["status"], "indexed")

            list_res = client.get("/api/kb/documents")
            self.assertEqual(list_res.status_code, 200)
            self.assertTrue(any(d["doc_id"] == "api_note" for d in list_res.json()["documents"]))

            del_res = client.delete("/api/kb/documents/api_note")
            self.assertEqual(del_res.status_code, 200)

            start_res = client.post("/api/chat/start", json={"query": "Analyze EdgeAnalyzer"})
            self.assertEqual(start_res.status_code, 200)
            tid = start_res.json()["thread_id"]

            resume_res = client.post(
                f"/api/chat/resume/{tid}",
                json={"approved_action_ids": ["act_save_vault"]},
            )
            self.assertEqual(resume_res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
