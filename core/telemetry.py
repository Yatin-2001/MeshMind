"""Per-node telemetry records, cost calculation, JSONL logging, and summary tables."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from rich.table import Table

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig


class NodeTelemetryRecord(TypedDict):
    run_id: str
    thread_id: str
    track: Literal["cloud", "edge"]
    node: str
    model_or_tool: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float | None
    status: Literal["ok", "degraded", "error", "skipped"]
    detail: str
    timestamp_ms: int


def compute_cost_usd(
    profile: "ProfileConfig",
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Compute estimated USD cost for Cloud runs or 0.0 for local Edge runs."""
    if profile.track_name == "edge":
        return 0.0
    cost = (prompt_tokens / 1000.0) * profile.price_per_1k_prompt + (
        completion_tokens / 1000.0
    ) * profile.price_per_1k_completion
    return round(cost, 6)


def record_node_telemetry(
    *,
    profile: "ProfileConfig",
    run_id: str,
    thread_id: str,
    node: str,
    model_or_tool: str,
    start_ts: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    status: Literal["ok", "degraded", "error", "skipped"] = "ok",
    detail: str = "",
    acl_gate: "WriteAccessGate | None" = None,
) -> dict[str, Any]:
    """Create a standardized telemetry record and append it to outputs/telemetry.jsonl."""
    latency_ms = max(0, int(round((time.perf_counter() - start_ts) * 1000)))
    cost_usd = compute_cost_usd(profile, prompt_tokens, completion_tokens)
    record: dict[str, Any] = {
        "run_id": run_id or thread_id,
        "thread_id": thread_id,
        "track": profile.track_name,
        "node": node,
        "model_or_tool": model_or_tool,
        "latency_ms": latency_ms,
        "prompt_tokens": int(prompt_tokens),
        "completion_tokens": int(completion_tokens),
        "estimated_cost_usd": cost_usd,
        "status": status,
        "detail": detail,
        "timestamp_ms": int(time.time() * 1000),
    }

    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        if acl_gate is not None:
            acl_gate.append_text("telemetry_logger", profile.telemetry_jsonl_path, line)
        else:
            profile.telemetry_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with profile.telemetry_jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except Exception:
        pass

    return record


def format_telemetry_table(
    execution_log: list[dict[str, Any]],
    track: str = "cloud",
) -> Table:
    """Render a Rich summary table of per-node latency, tokens, cost, and status."""
    title = (
        "MeshMind Execution Summary (Cloud / OpenRouter)"
        if track == "cloud"
        else "MeshMind Execution Summary (Local EdgeAnalyzer Mesh)"
    )
    table = Table(title=title)
    table.add_column("Node", style="cyan")
    table.add_column("Model / Tool", style="white")
    table.add_column("Latency", justify="right")
    table.add_column("Prompt Tok", justify="right")
    table.add_column("Comp Tok", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Status", style="green")
    table.add_column("Detail")

    total_ms = 0
    total_pt = 0
    total_ct = 0
    total_cost = 0.0

    for row in execution_log:
        ms = int(row.get("latency_ms", int(float(row.get("latency_s", 0.0)) * 1000)))
        pt = int(row.get("prompt_tokens", 0))
        ct = int(row.get("completion_tokens", 0))
        cost = row.get("estimated_cost_usd")
        total_ms += ms
        total_pt += pt
        total_ct += ct
        if isinstance(cost, (int, float)):
            total_cost += float(cost)

        cost_str = "FREE (local)" if track == "edge" else f"${float(cost or 0.0):.5f}"
        status = str(row.get("status", "ok"))
        status_cell = (
            status
            if status == "ok"
            else (f"[yellow]{status}[/yellow]" if status in {"degraded", "skipped"} else f"[red]{status}[/red]")
        )
        table.add_row(
            str(row.get("node", "")),
            str(row.get("model_or_tool", row.get("model", ""))),
            f"{ms} ms",
            str(pt),
            str(ct),
            cost_str,
            status_cell,
            str(row.get("detail", ""))[:58],
        )

    table.add_section()
    total_cost_str = "FREE (local)" if track == "edge" else f"${total_cost:.5f}"
    table.add_row(
        "TOTAL",
        "-",
        f"{total_ms} ms",
        str(total_pt),
        str(total_ct),
        total_cost_str,
        "-",
        "",
    )
    return table
