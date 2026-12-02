# MeshMind — Local-First Autonomous Personal Intelligence Engine

**MeshMind** is a multi-agent personal research, Hybrid RAG, and approval-gated productivity engine built on **LangGraph (`StateGraph`)**. It runs natively as a registered agent inside [**EdgeAnalyzer**](https://github.com/yatin-2001/edgeanalyzer) (`meshmind-edge`) across heterogeneous local hardware (Desktop RTX 3060 Supernode + Android Mobile Worker) with **zero cloud API cost**, and also ships a parallel **Cloud + Web UI** profile (`meshmind-cloud`) backed by OpenRouter and Langfuse Cloud.

> **Companion Infrastructure Repository — [EdgeAnalyzer](https://github.com/Yatin-2001/EdgeAnalyzer)**
> MeshMind intentionally decouples agent orchestration from model serving. **This repository (`meshmind`)** contains the complete 9-stage LangGraph orchestrator, Hybrid RAG engine, runtime skills, ACL/HITL guardrails, offline test suite, and standalone Cloud Web UI. **[EdgeAnalyzer](https://github.com/Yatin-2001/EdgeAnalyzer)** is the companion local inference mesh (Desktop Daemon + React Admin UI + Android Kotlin/GGUF Worker) used to run Track B (`meshmind-edge`) across local desktop GPU and mobile hardware.

## Architecture Overview

MeshMind enforces a strict separation of concerns: **MeshMind** owns workflow orchestration, durable SQLite checkpointing, Hybrid RAG, runtime skills, and safety guardrails, while **EdgeAnalyzer** acts as a drop-in OpenAI-compatible inference gateway (`http://127.0.0.1:8080/v1`) scheduling models across local desktop and mobile devices.

```mermaid
%%{init: {"flowchart": {"htmlLabels": true, "nodeSpacing": 60, "rankSpacing": 70}, "themeVariables": {"fontSize": "16px"}}}%%
flowchart TD
    START([START]) --> KB_IDX["1. ensure_kb_<br/>indexed<br/>Incremental<br/>SHA-256<br/>CPU ONNX"]
    KB_IDX --> PLAN["2. supervisor_<br/>plan<br/>Structured Plan<br/>Deterministic<br/>Hardening"]

    PLAN -->|"Parallel fan-out"| RES["3a. research_<br/>agent<br/>Tavily Search<br/>Mobile Worker"]
    PLAN -->|"Parallel fan-out"| KNOW["3b. knowledge_<br/>agent<br/>SQLite FTS5<br/>Cosine RRF"]
    PLAN -->|"Parallel fan-out"| SKILL["3c. skill_<br/>agent<br/>Runtime-<br/>Discovered<br/>Plugins"]

    RES --> JOIN["4. barrier_<br/>join<br/>Deduplication<br/>Context Stats"]
    KNOW --> JOIN
    SKILL --> JOIN

    JOIN --> ANALYZE["5. analysis_<br/>agent<br/>Bounded Category<br/>Truncation"]
    ANALYZE --> SYNTH["6. synthesis_<br/>and_verify_<br/>agent<br/>Markdown Draft<br/>Citation Audit<br/>Judge"]

    SYNTH -->|"Below threshold<br/>within token ceiling"| PLAN
    SYNTH -->|"Verified<br/>writes draft_preview.md"| HITL["7. human_<br/>approval_gate<br/>LangGraph<br/>interrupt()"]

    HITL -->|"Reject with<br/>revise: feedback"| PLAN
    HITL -->|"Approved"| ACT["8. action_<br/>agent<br/>WriteAccessGate<br/>ACLs<br/>Ledger Commit"]
    HITL -->|"Rejected without<br/>revise prefix"| END([END])
    ACT --> END
```

## Core Engineering Highlights

* **9-Stage Hardened LangGraph Pipeline (`graph/`):**

  * **Plain-Python Plan Hardening (`plan_hardening.py`):** Jaccard query deduplication, profile-enforced query/skill caps, unknown-skill rejection, deterministic `task_id` hashing, and guaranteed non-empty branch fallback.

  * **Local-GGUF-Tolerant Structured Output (`nodes.py`):** Uses `json_mode` with outermost `{...}` JSON extraction, Pydantic alias normalization (`state.py`), degeneration tail cleanup, and pre-dispatch per-turn token ceiling checks (`core/token_budget.py`).

  * **Deterministic Citation Audit (`citation_audit.py`):** Non-LLM allowlist verification of `[doc_title | chunk_id]` tags and source URLs, plus `[SIMULATED]` market/FX data tracking.

  * **Fail-Closed Granular HITL (`approval.py`):** Pauses via `AsyncSqliteSaver` + `interrupt()`, writes `draft_preview.md` for inspection before committing anything to disk, supports cross-device approval (Desktop or Mobile) and `revise: <feedback>` loops, and blocks state-changing skill mutations unless explicitly authorized.

* **Offline-First Hybrid RAG (`rag/`):**

  * Incremental SHA-256 ingestion of `.md`, `.txt`, and `.pdf` files into SQLite WAL (`data/meshmind_rag.db`).

  * Combines sparse SQLite FTS5 BM25 search and dense cosine similarity using CPU ONNX embeddings (`BAAI/bge-small-en-v1.5` via `fastembed`, zero gateway `/v1/embeddings` dependency) fused via Reciprocal Rank Fusion:

    $$
    S_{\mathrm{RRF}}(c) = \frac{1}{60 + r_{\mathrm{dense}}(c)} + \frac{1}{60 + r_{\mathrm{sparse}}(c)}
    $$

* **Runtime-Discovered Skill Plugins (`skills/`):**

  * Folder-based plugins (`SKILL.md` + `skill.py`) with duplicate-name protection and terse vs. full prompt catalog rendering:

    * `stock_price` (read-only live quote with deterministic offline `[SIMULATED]` fallback and English-word ticker stopword guard).

    * `currency_conversion` (read-only 1-line FX conversion with offline fallback).

    * `paper_trading` (approval-gated portfolio ledger in `data/skills/paper_trading/ledger.db` with weighted-average cost accounting, realized P&L, and `order_id` idempotency).

* **Centralized Write-Access Control (`core/fs_acl.py`):**

  * Every filesystem write (`outputs/vault/`, `outputs/actions/`, `knowledge_base/`, `outputs/telemetry.jsonl`, `data/skills/<name>/`, and EdgeAnalyzer `run_dir`) is enforced through `WriteAccessGate`, blocking path traversals and cross-namespace writes.

## Human-in-the-Loop (HITL) Approval, Revision & Safety Controls

MeshMind pauses at `human_approval_gate` via LangGraph `interrupt()` backed by `AsyncSqliteSaver` (`data/meshmind_checkpoints.db`) before writing deliverables or mutating skill databases. While paused (`WAITING_FOR_INPUT`), the full draft and groundedness audit are available in `draft_preview.md`.

### How to Approve, Reject, or Trigger a Manual Revision

* **Approve:** Click **Approve** (Desktop Admin UI, Mobile App cross-device takeover, or Cloud UI) to save `final_report.md`, `tasks.json`, and `reminder_ics.txt` / `.ics` through `WriteAccessGate`.

* **Reject (Stop Immediately):** Leave the feedback box blank and click **Reject**. No vault files or trades are written.

* **Request a Revision (`revise:`):** To regenerate the report with your own critique before approving:

  1. In the **"Optional constraints or reviewer feedback..."** input box, start your comment with **`revise:`**, for example:

     ```text
     revise: Include all 5 EdgeAnalyzer limitations with exact details from my KB and remove unverified URLs.
     ```

  2. Click **Reject**.
     MeshMind detects the `revise:` prefix, appends your feedback to `verification_report["issues"]`, routes back to `supervisor_plan`, generates an updated `draft_preview.md`, and pauses again for your final approval. *(Using **Reject** as the trigger keeps the gate fail-closed—a typo never accidentally commits deliverables.)*

### Fail-Closed State-Changing Skills (`paper_trading`)

* During planning and gathering, `paper_trading` **only stages** the order and performs zero writes to `data/skills/paper_trading/ledger.db`.

* **EdgeAnalyzer UI (`meshmind-edge`):** State-changing fills are blocked on coarse **Approve** unless **`Allow Paper-Trade Execution on Approval`** (`approve_trades`) is explicitly toggled to `true` at launch.

* **Cloud Web UI (`meshmind-cloud`):** The `paper_trading` checkbox starts **unchecked by default** inside the granular approval card.

* Ledger fills are idempotent per `(thread_id, side, ticker, quantity)` and enforce cash/oversell validation and weighted-average cost accounting.

## Dual-Track Profiles

| Feature | Track B: `meshmind-edge` (Primary) | Track A: `meshmind-cloud` | 
| ----- | ----- | ----- | 
| **Manifest / Entrypoint** | `edge-agent.json` / `run_edge.py` | `agents/meshmind-cloud/edge-agent.json` / `run_cloud.py` | 
| **Inference Backend** | EdgeAnalyzer Local Mesh (`mesh/supervisor` on RTX 3060, `mesh/worker` on OnePlus 15) | OpenRouter (`openrouter/free`, `openai/gpt-4o-mini`, or user-selected models) | 
| **Routing Headers** | `use_responses_api=False` + 6 `x-edge-*` correlation & capability headers | Standard OpenAI-compatible client | 
| **Context / Turn Guard** | Hard `2,200`-token pre-dispatch ceiling (`n_ctx=4096` mobile-safe) | `60,000`-token ceiling | 
| **Observability & Cost** | Local `outputs/telemetry.jsonl` (`$0.00` local inference) | Langfuse Cloud + `outputs/telemetry.jsonl` + FastAPI Web UI | 

## Repository Layout

```text
meshmind/
├── edge-agent.json                 # EdgeAnalyzer MVP-4 manifest (meshmind-edge)
├── edge_adapter.py                 # build_agent() & build_initial_payload() for edge_runner.py
├── agents/meshmind-cloud/          # Separate EdgeAnalyzer manifest wrapper for Track A
├── core/                           # sqlite_factory.py, fs_acl.py, token_budget.py, telemetry.py
├── profiles/                       # base.py, edge_local.py, cloud_openrouter.py
├── rag/                            # db.py, ingest.py, retriever.py
├── skills/                         # registry.py, stock_price/, paper_trading/, currency_conversion/
├── tools/                          # mcp_tavily.py, productivity_actions.py
├── graph/                          # state.py, plan_hardening.py, citation_audit.py, approval.py, nodes.py, workflow.py
├── ui/                             # FastAPI SSE Web Chat, HITL & KB Upload UI (Track A)
├── tests/                          # fakes.py, test_offline.py (9 guardrail tests), e2e_offline.py
├── evals/                          # dataset.json & run_eval.py
├── run_edge.py                     # Standalone CLI for Track B
└── run_cloud.py                    # Standalone CLI & --ui launcher for Track A
```

## Quick Start & Verification

### 1. Install Dependencies & Pre-Warm Offline Embedder

```bash
cp .env.example .env
uv lock && uv sync --frozen

# Cache CPU ONNX embedding model locally so RAG works 100% offline
uv run python -c "from pathlib import Path; from rag.ingest import FastEmbedProvider; FastEmbedProvider('BAAI/bge-small-en-v1.5', Path('data/fastembed_cache')).embed_query('warmup'); print('EMBEDDER_READY')"
```

### 2. Run 100% Offline Guardrail & Dual-Track E2E Tests

```bash
uv run --extra dev pytest tests/test_offline.py -v
uv run python -m tests.e2e_offline
```

### 3. Run via EdgeAnalyzer (`meshmind-edge`)

1. Start Ollama and the EdgeAnalyzer Desktop Daemon (`cd desktop-daemon && npm run dev`), and toggle **Mobile Worker** ON in the EdgeAnalyzer Android app.

2. In the EdgeAnalyzer Desktop Admin UI (**Agents** panel), register the `meshmind/` folder and verify all 5 pre-flight gates pass (`READY`).

3. Launch **MeshMind (Edge Local Mesh)** from either the Desktop Admin UI or the Mobile App with `routing_mode="hybrid"`.

### 4. Run Cloud Web Chat, HITL & KB UI (`meshmind-cloud`)

Set `OPENROUTER_API_KEY` (works with free models like `openrouter/free` or `google/gemma-4-26b-a4b-it:free`) in `.env`, then launch:

```bash
uv run python run_cloud.py --ui
# Open http://127.0.0.1:8090
```

### 5. Inspect the Paper-Trading SQLite Ledger (`ledger.db`)

For interactive table browsing, connect a VS Code database client extension (e.g., *SQLite Viewer* or *Database Client*) directly to these SQLite database paths (relative to the `meshmind/` root):

* **Paper-Trading Ledger:** `data/skills/paper_trading/ledger.db` (tables: `account`, `positions`, `fills`)
* **Hybrid RAG Index:** `data/meshmind_rag.db`
* **LangGraph Checkpoints:** `data/meshmind_checkpoints.db`

Alternatively, you can inspect `data/skills/paper_trading/ledger.db` directly from PowerShell without any external DB tool:

```powershell
@'
import sqlite3
from pathlib import Path
from rich.console import Console
from rich.table import Table

db = Path("data/skills/paper_trading/ledger.db")
con = Console()
conn = sqlite3.connect(db)

cash = conn.execute("SELECT cash_balance FROM account").fetchone()
con.print(f"[bold cyan]Cash Balance:[/bold cyan] ${cash[0]:,.2f}")

t1 = Table(title="Positions (data/skills/paper_trading/ledger.db)")
for col in ("Ticker", "Qty", "Avg Cost"):
    t1.add_column(col)
for r in conn.execute("SELECT ticker, quantity, avg_cost FROM positions"):
    t1.add_row(r[0], str(r[1]), f"${r[2]:.2f}")
con.print(t1)

t2 = Table(title="Executed Fills (data/skills/paper_trading/ledger.db)")
for col in ("Order ID", "Side", "Ticker", "Qty", "Fill Price", "Simulated"):
    t2.add_column(col)
for r in conn.execute("SELECT order_id, side, ticker, quantity, fill_price, price_is_simulated FROM fills ORDER BY filled_at DESC"):
    t2.add_row(r[0], r[1], r[2], str(r[3]), f"${r[4]:.2f}", str(bool(r[5])))
con.print(t2)
conn.close()
'@ | uv run python -
```