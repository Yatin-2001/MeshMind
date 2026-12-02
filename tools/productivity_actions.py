"""ACL-gated idempotent productivity action tools (Vault report, tasks JSON, .ics calendar)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from core.fs_acl import WriteAccessGate


def _short_thread_suffix(thread_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", thread_id)
    return (clean or "default")[:12]


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return (slug[:max_len] or "meshmind_report").strip("_")


def _default_gate(base_dir: Path, run_dir: Path | None = None) -> WriteAccessGate:
    output_dir = base_dir.parent
    return WriteAccessGate(
        output_dir=output_dir,
        kb_dir=output_dir.parent / "knowledge_base",
        data_dir=output_dir.parent / "data",
        extra_run_dir=run_dir,
    )


def save_vault_report(
    vault_dir: Path,
    thread_id: str,
    title: str,
    markdown_content: str,
    *,
    acl_gate: WriteAccessGate | None = None,
    run_dir: Path | None = None,
) -> str:
    """Save a Markdown report to outputs/vault/ (and mirror to EdgeAnalyzer run_dir if active)."""
    gate = acl_gate or _default_gate(vault_dir, run_dir)
    suffix = _short_thread_suffix(thread_id)
    filename = f"{_slugify(title)}_{suffix}.md"
    target = vault_dir / filename
    written = gate.write_text("action_executor", target, markdown_content)

    if run_dir is not None:
        gate.write_text("action_executor", run_dir / "final_report.md", markdown_content)

    return str(written)


def export_tasks_json(
    actions_dir: Path,
    thread_id: str,
    tasks: list[dict[str, Any]],
    *,
    acl_gate: WriteAccessGate | None = None,
    run_dir: Path | None = None,
) -> str:
    """Write structured action items to outputs/actions/tasks_<thread>.json (and run_dir)."""
    gate = acl_gate or _default_gate(actions_dir, run_dir)
    suffix = _short_thread_suffix(thread_id)
    target = actions_dir / f"tasks_{suffix}.json"
    payload = {
        "thread_id": thread_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "task_count": len(tasks),
        "tasks": tasks,
    }
    serialized = json.dumps(payload, indent=2)
    written = gate.write_text("action_executor", target, serialized)

    if run_dir is not None:
        gate.write_text("action_executor", run_dir / "tasks.json", serialized)

    return str(written)


def _escape_ics_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


def create_ics_reminder(
    actions_dir: Path,
    thread_id: str,
    summary: str,
    description: str,
    start_dt: datetime | None = None,
    *,
    acl_gate: WriteAccessGate | None = None,
    run_dir: Path | None = None,
) -> str:
    """Generate an RFC 5545 .ics calendar reminder (and .txt companion in run_dir for Edge UI)."""
    gate = acl_gate or _default_gate(actions_dir, run_dir)
    suffix = _short_thread_suffix(thread_id)
    target = actions_dir / f"reminder_{suffix}.ics"

    now_utc = datetime.now(timezone.utc)
    start = start_dt or (now_utc + timedelta(days=1)).replace(
        hour=10, minute=0, second=0, microsecond=0
    )
    end = start + timedelta(minutes=30)

    fmt = "%Y%m%dT%H%M%SZ"
    ics_lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//MeshMind//Autonomous Productivity//EN",
        "CALSCALE:GREGORIAN",
        "BEGIN:VEVENT",
        f"UID:meshmind-{suffix}@local",
        f"DTSTAMP:{now_utc.strftime(fmt)}",
        f"DTSTART:{start.strftime(fmt)}",
        f"DTEND:{end.strftime(fmt)}",
        f"SUMMARY:{_escape_ics_text(summary)}",
        f"DESCRIPTION:{_escape_ics_text(description[:500])}",
        "END:VEVENT",
        "END:VCALENDAR",
        "",
    ]
    ics_text = "\r\n".join(ics_lines)
    written = gate.write_text("action_executor", target, ics_text)

    if run_dir is not None:
        gate.write_text("action_executor", run_dir / "reminder_ics.txt", ics_text)

    return str(written)
