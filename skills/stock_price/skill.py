"""Read-only Stock Price Lookup Skill with English-word stopword guard & [SIMULATED] flag."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import TYPE_CHECKING, Any

from skills.base import BaseSkill, SkillResult

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig

TICKER_STOPWORDS = frozenset(
    {
        "BUY", "SELL", "HOLD", "STOCK", "STOCKS", "PRICE", "PRICES", "SHARE", "SHARES",
        "QUOTE", "QUOTES", "CHECK", "GET", "WHAT", "IS", "THE", "AND", "OR", "FOR", "OF",
        "TO", "IN", "AT", "ON", "BY", "WITH", "FROM", "CURRENT", "TODAY", "NOW", "PLEASE",
        "USD", "INR", "EUR", "GBP", "JPY", "SGD", "AED",
        "AI", "CEO", "CFO", "CTO", "IPO", "ETF", "API", "RAG", "LLM", "GPU", "VRAM",
        "MARKET", "ORDER", "LIMIT", "PAPER", "TRADE", "TRADING", "PORTFOLIO", "MY", "A", "AN",
    }
)

OFFLINE_SAMPLE_QUOTES: dict[str, dict[str, Any]] = {
    "NVDA": {"price": 142.50, "currency": "USD", "exchange": "NASDAQ"},
    "AAPL": {"price": 229.80, "currency": "USD", "exchange": "NASDAQ"},
    "MSFT": {"price": 418.20, "currency": "USD", "exchange": "NASDAQ"},
    "GOOGL": {"price": 176.40, "currency": "USD", "exchange": "NASDAQ"},
    "AMZN": {"price": 208.15, "currency": "USD", "exchange": "NASDAQ"},
    "META": {"price": 585.00, "currency": "USD", "exchange": "NASDAQ"},
    "TSLA": {"price": 338.60, "currency": "USD", "exchange": "NASDAQ"},
    "TCS.NS": {"price": 4125.00, "currency": "INR", "exchange": "NSE"},
    "INFY.NS": {"price": 1865.50, "currency": "INR", "exchange": "NSE"},
}


def extract_tickers(raw_text: str) -> list[str]:
    """Extract valid ticker symbols while rejecting uppercase English/trading stopwords."""
    candidates = re.findall(r"\b[A-Za-z]{1,6}(?:\.[A-Za-z]{1,3})?\b", raw_text.upper())
    tickers: list[str] = []
    for tok in candidates:
        base = tok.split(".")[0]
        if tok in TICKER_STOPWORDS or base in TICKER_STOPWORDS:
            continue
        if tok not in tickers:
            tickers.append(tok)
    return tickers[:5]


def _fetch_yahoo_quote(ticker: str) -> dict[str, Any] | None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=1d"
    req = urllib.request.Request(url, headers={"User-Agent": "MeshMind/0.2"})
    with urllib.request.urlopen(req, timeout=4.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    result = payload.get("chart", {}).get("result", [])
    if not result:
        return None
    meta = result[0].get("meta", {})
    price = meta.get("regularMarketPrice")
    if price is None:
        return None
    return {
        "ticker": ticker,
        "price": round(float(price), 2),
        "currency": meta.get("currency", "USD"),
        "exchange": meta.get("exchangeName", "UNKNOWN"),
        "simulated": False,
        "source": "yahoo_finance_live",
        "source_url": f"https://finance.yahoo.com/quote/{ticker}",
    }


def lookup_single_quote(ticker: str) -> dict[str, Any]:
    """Fetch live quote or return deterministic [SIMULATED] offline quote."""
    clean = ticker.upper().strip()
    try:
        live = _fetch_yahoo_quote(clean)
        if live is not None:
            return live
    except Exception:
        pass

    sample = OFFLINE_SAMPLE_QUOTES.get(
        clean, {"price": 100.00, "currency": "USD", "exchange": "OFFLINE_SIM"}
    )
    return {
        "ticker": clean,
        "price": float(sample["price"]),
        "currency": sample["currency"],
        "exchange": sample["exchange"],
        "simulated": True,
        "source": "offline_simulated",
        "source_url": f"https://finance.yahoo.com/quote/{clean}",
    }


class StockPriceSkill(BaseSkill):
    name = "stock_price"
    mode = "read_only"

    def execute_read(
        self,
        query: str,
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
    ) -> SkillResult:
        tickers = extract_tickers(query)
        if not tickers:
            return SkillResult(
                skill_name=self.name,
                status="error",
                summary="No valid stock ticker symbols found in input.",
            )

        quotes = [lookup_single_quote(t) for t in tickers]
        any_simulated = any(bool(q["simulated"]) for q in quotes)

        parts: list[str] = []
        for q in quotes:
            sim_tag = " [SIMULATED]" if q["simulated"] else ""
            parts.append(
                f"{q['ticker']}: {q['price']:.2f} {q['currency']} ({q['exchange']}){sim_tag}"
            )

        return SkillResult(
            skill_name=self.name,
            status="ok",
            summary="Quotes: " + "; ".join(parts),
            data={"quotes": quotes, "simulated": any_simulated},
            simulated=any_simulated,
            proposed_actions=[],
        )
