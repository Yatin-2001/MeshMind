"""LangGraph State Definitions and Local-Model-Tolerant Pydantic Schemas for MeshMind."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field, field_validator, model_validator


def _coerce_str_list(val: Any) -> list[str]:
    """Accept plain string, list[str], or list[dict] (e.g. [{'query': '...'}]) from local LLMs."""
    if val is None:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if not isinstance(val, list):
        return [str(val).strip()] if str(val).strip() else []
    out: list[str] = []
    for item in val:
        if isinstance(item, str):
            if item.strip():
                out.append(item.strip())
        elif isinstance(item, dict):
            for k in ("query", "q", "text", "question", "topic", "content", "value", "title"):
                if item.get(k):
                    out.append(str(item[k]).strip())
                    break
            else:
                vals = [str(v).strip() for v in item.values() if v]
                if vals:
                    out.append(" ".join(vals))
        elif item is not None:
            s = str(item).strip()
            if s:
                out.append(s)
    return out


class MeshMindState(TypedDict, total=False):
    """Shared state dictionary passed between all nodes in the MeshMind StateGraph."""

    user_request: str
    thread_id: str
    run_id: str
    trace_id: str
    run_dir: str | None

    research_queries: list[str]
    kb_queries: list[str]
    skill_calls: list[dict[str, str]]
    plan_tasks: list[dict[str, str]]

    research_findings: Annotated[list[dict[str, Any]], operator.add]
    knowledge_chunks: Annotated[list[dict[str, Any]], operator.add]
    skill_results: Annotated[list[dict[str, Any]], operator.add]
    pending_skill_actions: Annotated[list[dict[str, Any]], operator.add]

    context_stats: dict[str, Any]
    comparative_analysis: str
    draft_report: str
    draft: str
    final_answer: str
    report_title: str
    verification_report: dict[str, Any]
    revision_count: int

    approval_decision: dict[str, Any] | None
    approve_trades: bool
    proposed_actions: list[dict[str, Any]]
    executed_actions: list[dict[str, Any]]

    todos: list[dict[str, str]]
    execution_log: Annotated[list[dict[str, Any]], operator.add]


class SubagentBranchInput(TypedDict):
    task_id: str
    query: str
    user_request: str
    thread_id: str
    run_id: str
    trace_id: str


class SkillBranchInput(TypedDict):
    task_id: str
    skill_name: str
    skill_input: str
    user_request: str
    thread_id: str
    run_id: str
    trace_id: str


class SkillCallItem(BaseModel):
    skill_name: str = Field(description="Exact registered skill name (e.g. 'stock_price').")
    skill_input: str = Field(description="Argument string matching the skill's input format.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if not d.get("skill_name"):
            for k in ("name", "skill", "tool", "tool_name"):
                if d.get(k):
                    d["skill_name"] = str(d[k]).strip()
                    break
        if "skill_input" not in d or d.get("skill_input") is None:
            for k in ("input", "args", "argument", "arguments", "query", "params", "value", "ticker"):
                if k in d and d[k] is not None:
                    d["skill_input"] = str(d[k]).strip()
                    break
            else:
                d["skill_input"] = ""
        elif not isinstance(d["skill_input"], str):
            d["skill_input"] = str(d["skill_input"])
        return d


class ExecutionPlan(BaseModel):
    research_queries: list[str] = Field(
        description="Focused web search queries for external research (empty list if not needed).",
        default_factory=list,
    )
    kb_queries: list[str] = Field(
        description="Focused personal knowledge-base queries for Hybrid RAG.",
        default_factory=list,
    )
    skill_calls: list[SkillCallItem] = Field(
        description="Optional registered skill invocations relevant to the user's request.",
        default_factory=list,
    )

    @field_validator("research_queries", "kb_queries", mode="before")
    @classmethod
    def _coerce_queries(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)

    @field_validator("skill_calls", mode="before")
    @classmethod
    def _coerce_skill_calls(cls, v: Any) -> list[Any]:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        return list(v) if isinstance(v, list) else []


class ExtractedTask(BaseModel):
    title: str = Field(description="Concise, actionable task title.")
    priority: Literal["high", "medium", "low"] = Field(default="medium")
    rationale: str = Field(default="", description="Why this task matters based on the analysis.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_task(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"title": data.strip(), "priority": "medium", "rationale": ""}
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if not d.get("title"):
            for k in ("task", "name", "action", "description"):
                if d.get(k):
                    d["title"] = str(d[k]).strip()
                    break
        prio = str(d.get("priority", "medium")).strip().lower()
        d["priority"] = prio if prio in {"high", "medium", "low"} else "medium"
        if "rationale" not in d or d["rationale"] is None:
            d["rationale"] = str(d.get("reason") or d.get("details") or "")
        return d


class SynthesisOutput(BaseModel):
    report_title: str = Field(description="Short, descriptive Markdown report title.")
    markdown_report: str = Field(
        description="Complete Markdown report citing ONLY allowlisted [doc_title | chunk_id] tags and URLs."
    )
    tasks: list[ExtractedTask] = Field(
        description="3 to 6 concrete engineering or productivity tasks.",
        default_factory=list,
    )
    calendar_reminder_title: str = Field(
        default="Review MeshMind Report",
        description="Short calendar reminder title.",
    )
    calendar_reminder_summary: str = Field(
        default="Review generated findings and follow-up tasks.",
        description="Short calendar reminder summary.",
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_synthesis(cls, data: Any) -> Any:
        import json

        if not isinstance(data, dict):
            return data
        d = dict(data)
        if not d.get("report_title"):
            d["report_title"] = str(d.get("title") or "MeshMind Technical Report").strip()
        if not d.get("markdown_report"):
            for k in ("report", "markdown", "content", "body", "summary"):
                if d.get(k):
                    d["markdown_report"] = str(d[k])
                    break
            else:
                d["markdown_report"] = f"# {d['report_title']}\n"
        if not d.get("calendar_reminder_title") and d.get("reminder_title"):
            d["calendar_reminder_title"] = str(d["reminder_title"])
        if not d.get("calendar_reminder_summary") and d.get("reminder_summary"):
            d["calendar_reminder_summary"] = str(d["reminder_summary"])
        if d.get("tasks") is None:
            d["tasks"] = []

        # Rescue tasks if a small local model embedded a JSON array under "## Tasks" in markdown_report
        if not d["tasks"] and isinstance(d.get("markdown_report"), str):
            m = re.search(
                r"(?:^|\n)##\s*Tasks\s*\n+(?:```(?:json)?\s*)?(\[.*?\])(?:\s*```)?",
                d["markdown_report"],
                flags=re.DOTALL | re.IGNORECASE,
            )
            if m:
                try:
                    parsed_tasks = json.loads(m.group(1))
                    if isinstance(parsed_tasks, list) and parsed_tasks:
                        d["tasks"] = parsed_tasks
                        # Strip raw JSON array from final Markdown prose
                        d["markdown_report"] = (
                            d["markdown_report"][: m.start()].rstrip()
                            + d["markdown_report"][m.end() :]
                        ).strip()
                except Exception:
                    pass
        return d


class GroundednessCritique(BaseModel):
    score: int = Field(ge=1, le=10, description="Groundedness score from 1 to 10.")
    issues: list[str] = Field(
        default_factory=list,
        description="List of unsupported claims or citation gaps, if any.",
    )
    suggested_queries: list[str] = Field(
        default_factory=list,
        description="Optional targeted follow-up queries if score < threshold.",
    )
    summary: str = Field(default="", description="Brief 1-2 sentence verification verdict.")

    @model_validator(mode="before")
    @classmethod
    def _normalize_critique(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        d = dict(data)
        if "score" not in d or d["score"] is None:
            for k in ("groundedness_score", "rating", "quality_score"):
                if k in d and d[k] is not None:
                    d["score"] = d[k]
                    break
            else:
                d["score"] = 7
        raw_score = d["score"]
        if isinstance(raw_score, str):
            m = re.search(r"\d+(?:\.\d+)?", raw_score)
            raw_score = float(m.group(0)) if m else 7
        try:
            d["score"] = max(1, min(10, int(round(float(raw_score)))))
        except Exception:
            d["score"] = 7

        if "issues" not in d:
            for k in ("gaps", "problems", "unsupported_claims"):
                if k in d:
                    d["issues"] = d[k]
                    break
        d["issues"] = _coerce_str_list(d.get("issues"))
        d["suggested_queries"] = _coerce_str_list(d.get("suggested_queries"))
        if not d.get("summary"):
            d["summary"] = str(d.get("verdict") or d.get("reason") or d.get("feedback") or "")
        return d


SkillCall = SkillCallItem
SupervisorPlan = ExecutionPlan
SynthesisBundle = SynthesisOutput
FaithfulnessCheck = GroundednessCritique