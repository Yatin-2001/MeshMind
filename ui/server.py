"""FastAPI backend for MeshMind Cloud Web Chat, Granular HITL, SSE Streaming, and KB Upload."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import BaseModel, Field

from core.fs_acl import WriteAccessDeniedError, WriteAccessGate
from core.sqlite_factory import open_sqlite
from graph.workflow import compile_async_workflow
from profiles.base import ProfileConfig, build_chat_model
from profiles.cloud_openrouter import AVAILABLE_CLOUD_MODELS, build_langfuse_handler, get_cloud_profile
from rag.ingest import (
    Embedder,
    add_document,
    delete_document,
    ensure_kb_indexed,
    list_documents,
)
from run_cloud import build_initial_state
from tools.mcp_tavily import reset_seen_calls
from contextlib import asynccontextmanager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartChatRequest(BaseModel):
    query: str = Field(min_length=1)
    thread_id: str | None = None
    supervisor_model: str | None = None
    worker_model: str | None = None


class ResumeChatRequest(BaseModel):
    approved_action_ids: list[str] = Field(default_factory=list)
    edited_title: str | None = None
    edited_tasks: list[dict[str, Any]] | None = None
    reject_all: bool = False
    approve_state_changing_actions: bool = False


def create_app(
    *,
    profile_factory: Callable[..., ProfileConfig] | None = None,
    embedder: Embedder | None = None,
    llm_factory: Callable[..., Any] = build_chat_model,
    search_fn: Any = None,
) -> FastAPI:
    """Create the MeshMind Cloud FastAPI application (supports injectable fakes for testing)."""
    active_tasks: set[asyncio.Task[Any]] = set()

    def _spawn(coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)
        return task

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        yield
        pending = list(active_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    app = FastAPI(title="MeshMind Cloud UI", version="0.2.0", lifespan=_lifespan)

    def _get_profile(
        sup_model: str | None = None,
        wrk_model: str | None = None,
    ) -> ProfileConfig:
        if profile_factory is not None:
            return profile_factory()
        return get_cloud_profile(
            supervisor_model_override=sup_model,
            worker_model_override=wrk_model,
            require_api_key=False,
        )

    thread_queues: dict[str, list[asyncio.Queue[tuple[int, dict[str, Any]]]]] = {}
    thread_history: dict[str, list[dict[str, Any]]] = {}
    thread_meta: dict[str, dict[str, Any]] = {}
    thread_models: dict[str, tuple[str | None, str | None]] = {}

    def _publish(thread_id: str, event: dict[str, Any]) -> None:
        hist = thread_history.setdefault(thread_id, [])
        idx = len(hist)
        hist.append(event)
        for q in thread_queues.get(thread_id, []):
            q.put_nowait((idx, event))

    async def _drive_graph(
        thread_id: str,
        graph_input: Any,
        sup_model: str | None = None,
        wrk_model: str | None = None,
    ) -> None:
        profile = _get_profile(sup_model, wrk_model)
        profile.ensure_directories()
        kwargs: dict[str, Any] = {"embedder": embedder, "llm_factory": llm_factory}
        if search_fn is not None:
            kwargs["search_fn"] = search_fn

        graph, conn = await compile_async_workflow(profile, **kwargs)
        try:
            handler = build_langfuse_handler(profile, thread_id)
            cfg: dict[str, Any] = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": profile.recursion_limit,
            }
            if handler is not None:
                cfg["callbacks"] = [handler]

            thread_meta.setdefault(thread_id, {})["status"] = "running"
            thread_meta[thread_id]["updated_at"] = int(time.time())
            _publish(thread_id, {"type": "status", "status": "running", "thread_id": thread_id})

            interrupted_payload = None
            async for chunk in graph.astream(graph_input, config=cfg, stream_mode="updates"):
                if not isinstance(chunk, dict):
                    continue
                for node_name, payload in chunk.items():
                    if node_name == "__interrupt__":
                        raw_int = payload[0].value if isinstance(payload, (list, tuple)) and payload else payload
                        interrupted_payload = raw_int
                        thread_meta[thread_id]["status"] = "waiting_for_approval"
                        thread_meta[thread_id]["updated_at"] = int(time.time())
                        _publish(
                            thread_id,
                            {
                                "type": "interrupt",
                                "thread_id": thread_id,
                                "payload": raw_int,
                            },
                        )
                    elif isinstance(payload, dict):
                        _publish(
                            thread_id,
                            {
                                "type": "node_update",
                                "thread_id": thread_id,
                                "node": node_name,
                                "data": {
                                    k: v
                                    for k, v in payload.items()
                                    if k in {
                                        "research_queries",
                                        "kb_queries",
                                        "skill_calls",
                                        "research_findings",
                                        "knowledge_chunks",
                                        "skill_results",
                                        "context_stats",
                                        "report_title",
                                        "draft_report",
                                        "verification_report",
                                        "executed_actions",
                                        "todos",
                                        "execution_log",
                                    }
                                },
                            },
                        )

            if interrupted_payload is None:
                snap = await graph.aget_state(cfg)
                vals = snap.values if snap else {}
                thread_meta[thread_id]["status"] = "completed"
                thread_meta[thread_id]["updated_at"] = int(time.time())
                _publish(
                    thread_id,
                    {
                        "type": "completed",
                        "thread_id": thread_id,
                        "report_title": vals.get("report_title", ""),
                        "draft_report": vals.get("draft_report", ""),
                        "verification_report": vals.get("verification_report", {}),
                        "executed_actions": vals.get("executed_actions", []),
                        "execution_log": vals.get("execution_log", []),
                    },
                )
        except GraphRecursionError:
            thread_meta[thread_id]["status"] = "error"
            _publish(
                thread_id,
                {"type": "error", "thread_id": thread_id, "error": "Graph recursion limit reached."},
            )
        except Exception as exc:
            thread_meta[thread_id]["status"] = "error"
            _publish(
                thread_id,
                {"type": "error", "thread_id": thread_id, "error": str(exc)},
            )
        finally:
            await conn.close()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            return HTMLResponse("<h1>MeshMind UI</h1><p>Missing static/index.html</p>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        profile = _get_profile()
        return {
            "models": AVAILABLE_CLOUD_MODELS,
            "default_supervisor_model": profile.supervisor_model,
            "default_worker_model": profile.worker_model,
        }

    @app.get("/api/threads")
    async def get_threads() -> dict[str, Any]:
        profile = _get_profile()
        profile.ensure_directories()
        items: dict[str, dict[str, Any]] = dict(thread_meta)

        if profile.checkpoints_db_path.is_file():
            conn = open_sqlite(profile.checkpoints_db_path)
            try:
                tables = {
                    r["name"]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "checkpoints" in tables:
                    rows = conn.execute(
                        "SELECT DISTINCT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 50"
                    ).fetchall()
                    for r in rows:
                        tid = str(r["thread_id"])
                        items.setdefault(
                            tid,
                            {
                                "thread_id": tid,
                                "query": tid,
                                "status": "checkpointed",
                                "updated_at": 0,
                            },
                        )
            finally:
                conn.close()

        ordered = sorted(
            items.values(), key=lambda x: int(x.get("updated_at", 0)), reverse=True
        )
        return {"threads": ordered}

    @app.post("/api/chat/start")
    async def start_chat(req: StartChatRequest) -> dict[str, Any]:
        reset_seen_calls()
        tid = req.thread_id or f"cloud-{uuid.uuid4().hex[:8]}"
        thread_history[tid] = []
        thread_models[tid] = (req.supervisor_model, req.worker_model)
        thread_meta[tid] = {
            "thread_id": tid,
            "query": req.query,
            "status": "running",
            "updated_at": int(time.time()),
        }
        initial = build_initial_state(req.query, tid)
        _spawn(_drive_graph(tid, initial, req.supervisor_model, req.worker_model))

        return {"thread_id": tid, "status": "running"}

    @app.get("/api/chat/stream/{thread_id}")
    async def stream_chat(thread_id: str, after: int = 0) -> StreamingResponse:
        async def event_generator():
            q: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue()
            thread_queues.setdefault(thread_id, []).append(q)
            try:
                history = list(thread_history.get(thread_id, []))
                cursor = max(0, after)
                for idx in range(cursor, len(history)):
                    past = history[idx]
                    yield f"id: {idx + 1}\ndata: {json.dumps(past, default=str)}\n\n"
                    cursor = idx + 1
                    if past.get("type") in {"completed", "error"}:
                        return

                while True:
                    idx, evt = await q.get()
                    if idx < cursor:
                        continue
                    yield f"id: {idx + 1}\ndata: {json.dumps(evt, default=str)}\n\n"
                    cursor = idx + 1
                    if evt.get("type") in {"completed", "error"}:
                        break
            finally:
                if thread_id in thread_queues and q in thread_queues[thread_id]:
                    thread_queues[thread_id].remove(q)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/resume/{thread_id}")
    async def resume_chat(thread_id: str, req: ResumeChatRequest) -> dict[str, Any]:
        sup_m, wrk_m = thread_models.get(thread_id, (None, None))
        resume_payload: dict[str, Any] = {
            "approved_action_ids": req.approved_action_ids,
            "reject_all": req.reject_all,
            "approve_state_changing_actions": req.approve_state_changing_actions,
        }
        if req.edited_title is not None:
            resume_payload["edited_title"] = req.edited_title
        if req.edited_tasks is not None:
            resume_payload["edited_tasks"] = req.edited_tasks

        _spawn(_drive_graph(thread_id, Command(resume=resume_payload), sup_m, wrk_m))
        return {"thread_id": thread_id, "status": "resuming"}

    @app.get("/api/kb/documents")
    async def api_list_kb_documents() -> dict[str, Any]:
        profile = _get_profile()
        profile.ensure_directories()
        docs = list_documents(profile.rag_db_path)
        return {"documents": docs}

    @app.post("/api/kb/upload")
    async def api_upload_kb_document(file: UploadFile = File(...)) -> dict[str, Any]:
        profile = _get_profile()
        profile.ensure_directories()
        acl_gate = WriteAccessGate.from_profile(profile)
        raw = await file.read()
        try:
            res = add_document(
                raw,
                file.filename or "upload.md",
                profile.kb_dir,
                profile.rag_db_path,
                acl_gate,
                embedder=embedder,
                chunk_size=profile.chunk_size_chars,
                chunk_overlap=profile.chunk_overlap_chars,
            )
            return res
        except WriteAccessDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/kb/reindex")
    async def api_reindex_kb() -> dict[str, Any]:
        profile = _get_profile()
        profile.ensure_directories()
        stats = ensure_kb_indexed(profile, embedder=embedder)
        return {"status": "ok", "stats": stats}

    @app.delete("/api/kb/documents/{doc_id}")
    async def api_delete_kb_document(doc_id: str) -> dict[str, Any]:
        profile = _get_profile()
        profile.ensure_directories()
        acl_gate = WriteAccessGate.from_profile(profile)
        try:
            deleted = delete_document(
                doc_id, profile.kb_dir, profile.rag_db_path, acl_gate
            )
        except WriteAccessDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"status": "deleted", "doc_id": doc_id}

    @app.get("/api/artifacts/download")
    async def api_download_artifact(path: str):
        profile = _get_profile()
        out_root = profile.output_dir.resolve()
        candidate = Path(path).resolve()
        if not candidate.is_relative_to(out_root) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found or outside outputs/")
        return FileResponse(path=str(candidate), filename=candidate.name)

    return app


app = create_app()
