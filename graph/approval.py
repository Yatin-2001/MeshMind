"""Granular Human-in-the-Loop approval payload builder and fail-closed resume parser."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("meshmind.approval")


def build_proposed_actions(
    *,
    report_title: str,
    tasks: list[dict[str, Any]],
    reminder_title: str,
    reminder_summary: str,
    pending_skill_actions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the numbered list of proposed productivity and skill actions."""
    actions: list[dict[str, Any]] = [
        {
            "action_id": "act_save_vault",
            "type": "save_vault",
            "label": f"Save Markdown report to Knowledge Vault ('{report_title}')",
            "requires_explicit_approval": False,
            "payload": {"title": report_title},
        },
        {
            "action_id": "act_export_tasks",
            "type": "export_tasks",
            "label": f"Export {len(tasks)} extracted action items to tasks.json",
            "requires_explicit_approval": False,
            "payload": {"tasks": tasks},
        },
        {
            "action_id": "act_create_calendar",
            "type": "create_calendar",
            "label": f"Create .ics calendar reminder ('{reminder_title}')",
            "requires_explicit_approval": False,
            "payload": {
                "summary": reminder_title,
                "description": reminder_summary or f"Review MeshMind report: {report_title}",
            },
        },
    ]

    latest_skill_actions: dict[str, dict[str, Any]] = {}
    for sa in pending_skill_actions:
        if not isinstance(sa, dict):
            continue
        aid = str(sa.get("action_id") or "").strip()
        if not aid or aid in {a["action_id"] for a in actions}:
            continue
        latest_skill_actions[aid] = {
            "action_id": aid,
            "type": str(sa.get("type") or f"skill:{sa.get('skill', 'unknown')}"),
            "skill": str(sa.get("skill") or ""),
            "label": str(sa.get("label") or aid),
            "requires_explicit_approval": True,
            "payload": dict(sa.get("payload") or {}),
        }

    actions.extend(latest_skill_actions.values())
    return actions


def build_approval_interrupt_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Construct the HITL interrupt payload with full synthesis & judge context for Desktop/Mobile UIs."""
    verification = state.get("verification_report") or {}
    proposed = state.get("proposed_actions") or []
    report_title = str(state.get("report_title", "MeshMind Report"))
    draft_report = str(state.get("draft_report", "")).strip()

    score = int(verification.get("score", 0))
    summary = str(verification.get("summary") or "").strip()
    issues = [str(i) for i in (verification.get("issues") or []) if str(i).strip()]
    valid_cites = list(verification.get("valid_citations") or [])
    hallucinated = list(verification.get("hallucinated_citations") or [])
    used_sim = bool(verification.get("used_simulated_data", False))

    lines = [
        f"Draft Report: {report_title}",
        f"Groundedness: {score}/10 | Valid Citations: {len(valid_cites)} | Hallucinated: {len(hallucinated)}",
    ]
    if used_sim:
        lines.append("WARNING: Contains [SIMULATED] offline market/FX data.")
    if summary:
        lines.append(f"Judge Verdict: {summary}")
    if issues:
        lines.append("Flagged Issues: " + "; ".join(issues[:4]))
    else:
        lines.append("Flagged Issues: None")
    if hallucinated:
        lines.append("Unverified Citations: " + ", ".join(hallucinated[:4]))

    excerpt = draft_report[:700] + ("..." if len(draft_report) > 700 else "")
    if excerpt:
        lines.append("")
        lines.append("--- Draft Preview (full draft in Artifacts: draft_preview.md) ---")
        lines.append(excerpt)

    lines.append("")
    lines.append("Tip: Approve to save deliverables, Reject to stop, or enter 'revise: <feedback>' + Reject to regenerate.")

    return {
        "kind": "hitl_approval",
        "message": "\n".join(lines),
        "tasks": [f"[{i}] {a['label']}" for i, a in enumerate(proposed, 1)],
        "score": score,
        "used_simulated_data": used_sim,
        "hallucinated_citations": hallucinated,
        "report_preview": draft_report[:1200],
        "report_title": report_title,
        "verification_report": verification,
        "proposed_actions": proposed,
    }


def parse_approval_resume(
    decision: Any,
    proposed_actions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail-closed resume parser protecting state-changing skill actions from coarse approvals."""
    if not isinstance(decision, dict):
        logger.warning("Malformed HITL resume payload (non-dict: %r); failing closed.", type(decision))
        return {
            "approved": False,
            "rejected": True,
            "approved_action_ids": [],
            "warning": "Malformed approval payload; failing closed.",
        }

    recognized_keys = {
        "approved",
        "approved_action_ids",
        "decisions",
        "action",
        "reject_all",
        "approve_state_changing_actions",
    }
    if not any(k in decision for k in recognized_keys):
        logger.warning("Unrecognized HITL resume payload keys %s; failing closed.", list(decision.keys()))
        return {
            "approved": False,
            "rejected": True,
            "approved_action_ids": [],
            "warning": "Unrecognized approval fields; failing closed.",
        }

    # Check for human-triggered revision BEFORE rejection (user types "revise: <feedback>" + clicks Reject)
    constraints_text = str(decision.get("constraints") or "").strip()
    if constraints_text.lower().startswith("revise:"):
        feedback = constraints_text.split(":", 1)[1].strip() or "Improve groundedness and detail."
        return {
            "approved": False,
            "rejected": False,
            "revise_requested": True,
            "revision_feedback": feedback,
            "approved_action_ids": [],
        }

    # Explicit rejection
    if (
        decision.get("reject_all") is True
        or str(decision.get("action", "")).lower() == "reject"
        or decision.get("approved") is False
    ):
        return {
            "approved": False,
            "rejected": True,
            "approved_action_ids": [],
        }

    valid_by_id = {str(a["action_id"]): a for a in proposed_actions if a.get("action_id")}
    approved_ids: list[str] = []

    if isinstance(decision.get("approved_action_ids"), list):
        for raw_id in decision["approved_action_ids"]:
            aid = str(raw_id)
            if aid in valid_by_id and aid not in approved_ids:
                approved_ids.append(aid)
    elif isinstance(decision.get("decisions"), dict):
        for raw_id, flag in decision["decisions"].items():
            aid = str(raw_id)
            if flag is True and aid in valid_by_id and aid not in approved_ids:
                approved_ids.append(aid)
    elif decision.get("approved") is True or str(decision.get("action", "")).lower() in {"approve", "edit"}:
        allow_state_changing = bool(decision.get("approve_state_changing_actions", False))
        for act in proposed_actions:
            aid = str(act.get("action_id") or "")
            if not aid:
                continue
            if not act.get("requires_explicit_approval", False) or allow_state_changing:
                approved_ids.append(aid)

    edited_title = decision.get("edited_title") or decision.get("report_title")
    edited_tasks = decision.get("edited_tasks")
    if edited_tasks is None and isinstance(decision.get("tasks"), list):
        raw_tasks = decision["tasks"]
        # Ignore EdgeAnalyzer's "[1] Action label" preview lines; accept structured dicts or custom task lines
        if raw_tasks and all(isinstance(t, dict) for t in raw_tasks):
            edited_tasks = raw_tasks
        elif raw_tasks and not all(str(t).lstrip().startswith("[") for t in raw_tasks):
            edited_tasks = [
                {"title": str(t).strip(), "priority": "medium", "rationale": "Edited at HITL gate"}
                for t in raw_tasks
                if str(t).strip()
            ]

    return {
        "approved": len(approved_ids) > 0,
        "rejected": len(approved_ids) == 0,
        "approved_action_ids": approved_ids,
        "edited_title": str(edited_title).strip() if edited_title else None,
        "edited_tasks": list(edited_tasks) if isinstance(edited_tasks, list) else None,
    }