"""Read-only Currency Conversion Skill with 1-line compact output & [SIMULATED] fallback."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import TYPE_CHECKING

from skills.base import BaseSkill, SkillResult

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig

USD_REFERENCE_RATES: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.50,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 153.20,
    "SGD": 1.34,
    "AED": 3.6725,
}

FX_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*([A-Za-z]{3})\s*(?:to|in|->)\s*([A-Za-z]{3})\b",
    flags=re.IGNORECASE,
)


def _fetch_live_fx_rate(src: str, dst: str) -> float | None:
    url = f"https://open.er-api.com/v6/latest/{src}"
    req = urllib.request.Request(url, headers={"User-Agent": "MeshMind/0.2"})
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rates = payload.get("rates") or {}
    val = rates.get(dst)
    return float(val) if val is not None else None


class CurrencyConversionSkill(BaseSkill):
    name = "currency_conversion"
    mode = "read_only"

    def execute_read(
        self,
        query: str,
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
    ) -> SkillResult:
        match = FX_PATTERN.search(query.strip())
        if not match:
            return SkillResult(
                skill_name=self.name,
                status="error",
                summary="Invalid currency conversion format. Expected '<AMOUNT> <FROM> to <TO>' (e.g. '100 USD to INR').",
            )

        amount = float(match.group(1))
        src = match.group(2).upper()
        dst = match.group(3).upper()

        rate: float | None = None
        simulated = False
        try:
            rate = _fetch_live_fx_rate(src, dst)
        except Exception:
            rate = None

        if rate is None:
            if src not in USD_REFERENCE_RATES or dst not in USD_REFERENCE_RATES:
                return SkillResult(
                    skill_name=self.name,
                    status="error",
                    summary=f"Unsupported currency pair {src}->{dst} in offline reference table.",
                )
            rate = USD_REFERENCE_RATES[dst] / USD_REFERENCE_RATES[src]
            simulated = True

        converted = round(amount * rate, 2)
        sim_note = ", [SIMULATED]" if simulated else ""
        one_line = f"{amount:,.2f} {src} = {converted:,.2f} {dst} (rate: {rate:.4f}{sim_note})"

        return SkillResult(
            skill_name=self.name,
            status="ok",
            summary=one_line,
            data={
                "amount": amount,
                "from_currency": src,
                "to_currency": dst,
                "rate": round(rate, 6),
                "converted": converted,
                "simulated": simulated,
            },
            simulated=simulated,
            proposed_actions=[],
        )
