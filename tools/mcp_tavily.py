"""Tavily Search client via MCP with loud SDK fallback, duplicate guard, and Edge degradation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from typing import Any

from profiles.base import ProfileConfig

logger = logging.getLogger("meshmind.tavily")

_SEEN_CALLS: set[str] = set()


def reset_seen_calls() -> None:
    """Clear duplicate tool-call signatures (e.g., at the start of a run or explicit retry)."""
    _SEEN_CALLS.clear()


def _call_signature(tool_name: str, args: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


async def _search_via_mcp(
    query: str, max_results: int, tavily_api_key: str
) -> list[dict[str, Any]]:
    from langchain_mcp_adapters.client import MultiServerMCPClient  # type: ignore[import-not-found]

    client = MultiServerMCPClient(
        {
            "tavily": {
                "command": "npx",
                "args": ["-y", "tavily-mcp@latest"],
                "transport": "stdio",
                "env": {**os.environ, "TAVILY_API_KEY": tavily_api_key},
            }
        }
    )
    tools = await client.get_tools()
    search_tool = next((t for t in tools if "search" in t.name.lower()), None)
    if search_tool is None:
        raise RuntimeError("No search tool exposed by tavily-mcp server")

    raw_result = await search_tool.ainvoke(
        {"query": query, "max_results": max_results, "include_raw_content": True}
    )
    if isinstance(raw_result, str):
        try:
            parsed = json.loads(raw_result)
        except json.JSONDecodeError:
            return [{"title": "Tavily MCP Result", "url": "", "content": raw_result}]
    else:
        parsed = raw_result

    if isinstance(parsed, dict) and "results" in parsed:
        return list(parsed["results"])
    if isinstance(parsed, list):
        return parsed
    return [{"title": "Tavily MCP Result", "url": "", "content": str(parsed)}]


def _search_via_sdk(
    query: str, max_results: int, tavily_api_key: str
) -> list[dict[str, Any]]:
    from tavily import TavilyClient  # type: ignore[import-not-found]

    client = TavilyClient(api_key=tavily_api_key)
    resp = client.search(
        query=query,
        max_results=max_results,
        search_depth="advanced",
        include_raw_content=True,
    )
    return list(resp.get("results", []))


def search_tavily(
    query: str,
    profile: ProfileConfig,
    *,
    seen_calls: set[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run Tavily search with duplicate signature guard, snippet truncation, and graceful Edge degradation."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        if profile.track_name == "edge":
            logger.warning(
                "TAVILY_API_KEY is not set on Edge track; degrading web search cleanly to local KB/skills."
            )
            return [], "degraded_no_api_key"
        raise RuntimeError("TAVILY_API_KEY is not set. Add it to your .env file.")

    tracker = seen_calls if seen_calls is not None else _SEEN_CALLS
    sig = _call_signature("tavily_search", {"query": query.strip().lower(), "max_results": profile.max_search_results})
    if sig in tracker:
        logger.warning("Duplicate tavily_search call blocked for query=%r", query)
        return [], "duplicate_blocked"
    tracker.add(sig)

    use_mcp = os.getenv("TAVILY_USE_MCP", "true").lower() == "true"
    last_err: Exception | None = None
    raw_results: list[dict[str, Any]] = []
    transport = "sdk"

    for attempt in range(profile.max_retries + 1):
        try:
            if use_mcp:
                try:
                    raw_results = asyncio.run(
                        _search_via_mcp(query, profile.max_search_results, api_key)
                    )
                    transport = "mcp"
                except Exception as mcp_exc:
                    logger.warning(
                        "Tavily MCP transport failed (%s); falling back loudly to tavily-python SDK.",
                        mcp_exc,
                    )
                    raw_results = _search_via_sdk(query, profile.max_search_results, api_key)
                    transport = "sdk_fallback"
            else:
                raw_results = _search_via_sdk(query, profile.max_search_results, api_key)
                transport = "sdk"
            break
        except Exception as exc:
            last_err = exc
            if attempt < profile.max_retries:
                time.sleep(0.5 * (2**attempt))
            else:
                raise RuntimeError(f"Tavily search failed after retries: {last_err}") from exc

    normalized: list[dict[str, Any]] = []
    for item in raw_results[: profile.max_search_results]:
        content = item.get("raw_content") or item.get("content") or ""
        normalized.append(
            {
                "title": str(item.get("title") or "Untitled Source"),
                "url": str(item.get("url") or ""),
                "content": str(content)[: profile.max_snippet_chars],
                "score": item.get("score"),
            }
        )
    return normalized, transport
