"""Shared persistence, write-access control, telemetry, and token-budget guardrails."""

from core.fs_acl import WriteAccessDeniedError, WriteAccessGate
from core.sqlite_factory import open_async_sqlite, open_sqlite
from core.telemetry import (
    NodeTelemetryRecord,
    compute_cost_usd,
    format_telemetry_table,
    record_node_telemetry,
)
from core.token_budget import (
    TurnTokenBudgetExceeded,
    assert_turn_budget,
    estimate_tokens,
    truncate_with_marker,
)

__all__ = [
    "WriteAccessDeniedError",
    "WriteAccessGate",
    "open_sqlite",
    "open_async_sqlite",
    "NodeTelemetryRecord",
    "compute_cost_usd",
    "format_telemetry_table",
    "record_node_telemetry",
    "TurnTokenBudgetExceeded",
    "assert_turn_budget",
    "estimate_tokens",
    "truncate_with_marker",
]
