"""Deterministic token estimation, category truncation, and per-turn budget guards."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from profiles.base import ProfileConfig

logger = logging.getLogger("meshmind.budget")


class TurnTokenBudgetExceeded(RuntimeError):
    """Raised in strict mode when a prompt exceeds ProfileConfig.max_tokens_per_turn."""


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~3.8 chars per token)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.8))


def truncate_with_marker(
    text: str,
    max_chars: int,
    marker: str = "\n...[truncated]",
) -> tuple[str, bool]:
    """Truncate text cleanly to max_chars and append a visible truncation marker."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False
    if max_chars <= len(marker):
        return text[:max_chars], True
    keep = max_chars - len(marker)
    return text[:keep].rstrip() + marker, True


def assert_turn_budget(
    prompt_text: str,
    profile: "ProfileConfig",
    node_name: str,
    *,
    strict: bool | None = None,
) -> tuple[str, int, bool]:
    """Enforce profile.max_tokens_per_turn before dispatching an LLM prompt.

    Returns (final_prompt, estimated_tokens, was_trimmed).
    """
    est = estimate_tokens(prompt_text)
    ceiling = profile.max_tokens_per_turn
    if ceiling is None or est <= ceiling:
        return prompt_text, est, False

    enforce_strict = profile.strict_turn_budget if strict is None else strict
    if enforce_strict:
        raise TurnTokenBudgetExceeded(
            f"[{node_name}] Prompt estimated at {est} tokens exceeds max_tokens_per_turn={ceiling}."
        )

    max_chars = max(64, int(ceiling * 3.8))
    trimmed, _ = truncate_with_marker(
        prompt_text, max_chars=max_chars, marker="\n...[budget_trimmed]"
    )
    trimmed_est = estimate_tokens(trimmed)
    logger.warning(
        "[budget_trimmed] node=%s track=%s original_tokens=%d trimmed_tokens=%d ceiling=%d",
        node_name,
        profile.track_name,
        est,
        trimmed_est,
        ceiling,
    )
    return trimmed, trimmed_est, True
