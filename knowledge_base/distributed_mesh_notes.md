# Distributed Mesh & Personal Knowledge Notes

## Design Principles for Local-First Personal AI
- **Strict Separation of Concerns**: The orchestrator (MeshMind) owns state graphs, SQLite checkpoints (`meshmind_checkpoints.db`), Hybrid RAG (`meshmind_rag.db`), and tool execution. The inference mesh (EdgeAnalyzer) owns model scheduling, KV-cache management, and hardware routing.
- **Deterministic Grounding**: Personal knowledge retrieval uses SQLite FTS5 (`porter unicode61`) combined with Float32 cosine similarity and Reciprocal Rank Fusion (`k=60`). Every retrieved passage carries a `[doc_title | chunk_id]` citation tag.
- **Human-in-the-Loop Safety**: Write actions (saving to the Knowledge Vault, exporting `tasks.json`, or generating `.ics` calendar reminders) must always pause at a LangGraph `interrupt()` gate before execution.

## Benchmark Targets
- **Cloud Track (OpenRouter)**: Target < 18s end-to-end latency with `openai/gpt-4o-mini`, Recall@6 >= 0.85, Citation Integrity >= 95%.
- **Edge Track (Local Mesh)**: Target < 2,200 tokens per worker turn, Recall@3 >= 0.75, zero OOM events on 6 GB VRAM / 12 GB unified mobile RAM.

## MindSpace Vault Conventions
- Reports saved to `outputs/vault/` use deterministic filenames derived from `thread_id` so retries and checkpoint resumes remain idempotent.
- Action items extracted from synthesis reports are serialized to `outputs/actions/tasks_<thread_id>.json` with priority (`high`, `medium`, `low`) and due-date fields.
- Follow-up review reminders are exported as RFC 5545 `.ics` calendar events in `outputs/actions/reminder_<thread_id>.ics`.
