"""Deterministic plain-Python plan deduplication, budget capping, and skill validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from profiles.base import ProfileConfig
    from skills.registry import SkillRegistry


@dataclass(frozen=True)
class HardenedPlanResult:
    research_queries: list[str]
    kb_queries: list[str]
    skill_calls: list[dict[str, str]]
    tasks_with_ids: list[dict[str, str]]
    warnings: list[str] = field(default_factory=list)


def _normalize_query(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]+", " ", text.lower())
    return " ".join(cleaned.split())


def _token_set(text: str) -> set[str]:
    return set(_normalize_query(text).split())


def _is_near_duplicate(candidate: str, accepted: list[str], threshold: float = 0.8) -> bool:
    norm_c = _normalize_query(candidate)
    if not norm_c:
        return True
    toks_c = _token_set(candidate)
    for prev in accepted:
        if norm_c == _normalize_query(prev):
            return True
        toks_p = _token_set(prev)
        if toks_c and toks_p:
            union = toks_c | toks_p
            jaccard = len(toks_c & toks_p) / len(union)
            if jaccard >= threshold:
                return True
    return False


def _dedup_queries(queries: list[str], cap: int) -> list[str]:
    out: list[str] = []
    for q in queries:
        stripped = str(q or "").strip()
        if not stripped:
            continue
        if _is_near_duplicate(stripped, out):
            continue
        out.append(stripped)
        if len(out) >= max(0, cap):
            break
    return out


def make_deterministic_task_id(thread_id: str, kind: str, payload: str) -> str:
    raw = f"{thread_id}:{kind}:{payload.strip().lower()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def harden_execution_plan(
    raw_plan: Any,
    *,
    user_request: str,
    thread_id: str,
    profile: "ProfileConfig",
    registry: "SkillRegistry",
) -> HardenedPlanResult:
    """Validate, deduplicate, cap, and assign code-generated IDs to a raw LLM plan."""
    warnings: list[str] = []

    if hasattr(raw_plan, "model_dump"):
        plan_dict = raw_plan.model_dump()
    elif isinstance(raw_plan, dict):
        plan_dict = raw_plan
    else:
        plan_dict = {}

    raw_research = list(plan_dict.get("research_queries") or [])
    raw_kb = list(plan_dict.get("kb_queries") or [])
    raw_skills = list(plan_dict.get("skill_calls") or [])

    r_queries = _dedup_queries(raw_research, profile.max_research_queries)
    k_queries = _dedup_queries(raw_kb, profile.max_kb_queries)

    valid_skill_names = set(registry.list_names())
    seen_skill_sigs: set[str] = set()
    s_calls: list[dict[str, str]] = []

    for sc in raw_skills:
        if hasattr(sc, "model_dump"):
            sc_dict = sc.model_dump()
        elif isinstance(sc, dict):
            sc_dict = sc
        else:
            continue

        sname = str(sc_dict.get("skill_name") or "").strip()
        sinput = str(sc_dict.get("skill_input") or "").strip()
        if not sname:
            continue
        if sname not in valid_skill_names:
            warnings.append(f"Dropped unknown/invented skill '{sname}' not in registry.")
            continue
        sig = f"{sname}:{_normalize_query(sinput)}"
        if sig in seen_skill_sigs:
            continue
        seen_skill_sigs.add(sig)
        s_calls.append({"skill_name": sname, "skill_input": sinput or user_request})
        if len(s_calls) >= max(0, profile.max_skill_calls):
            break

    if not r_queries and not k_queries and not s_calls:
        fallback_q = user_request.strip() or "overview"
        k_queries = [fallback_q]
        warnings.append("Empty plan after hardening; injected user_request into kb_queries.")

    tasks_with_ids: list[dict[str, str]] = []
    for q in r_queries:
        tasks_with_ids.append(
            {
                "task_id": make_deterministic_task_id(thread_id, "research", q),
                "kind": "research",
                "query": q,
            }
        )
    for q in k_queries:
        tasks_with_ids.append(
            {
                "task_id": make_deterministic_task_id(thread_id, "kb", q),
                "kind": "kb",
                "query": q,
            }
        )
    for sc in s_calls:
        tasks_with_ids.append(
            {
                "task_id": make_deterministic_task_id(
                    thread_id, f"skill:{sc['skill_name']}", sc["skill_input"]
                ),
                "kind": "skill",
                "skill_name": sc["skill_name"],
                "skill_input": sc["skill_input"],
            }
        )

    return HardenedPlanResult(
        research_queries=r_queries,
        kb_queries=k_queries,
        skill_calls=s_calls,
        tasks_with_ids=tasks_with_ids,
        warnings=warnings,
    )
