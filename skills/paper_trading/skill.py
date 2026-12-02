"""Approval-Gated Paper-Trading Skill backed by an isolated SQLite ledger."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skills.base import BaseSkill, ProposedSkillAction, SkillResult

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig


def _load_sibling_module(mod_name: str, file_path: Path):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_LEDGER_MOD = _load_sibling_module(
    "meshmind_paper_trading_ledger", Path(__file__).resolve().parent / "ledger.py"
)
_STOCK_MOD = _load_sibling_module(
    "meshmind_stock_price_skill",
    Path(__file__).resolve().parents[1] / "stock_price" / "skill.py",
)

PaperTradingLedger = _LEDGER_MOD.PaperTradingLedger
lookup_single_quote = _STOCK_MOD.lookup_single_quote
TICKER_STOPWORDS = _STOCK_MOD.TICKER_STOPWORDS


def _parse_order_command(raw: str) -> tuple[str, str, int] | None:
    """Parse either 'BUY 5 AAPL' or 'BUY AAPL 5' (and SELL variants)."""
    text = raw.strip()
    m1 = re.search(r"\b(BUY|SELL)\s+(\d+)\s+([A-Za-z]{1,6}(?:\.[A-Za-z]{1,3})?)\b", text, re.I)
    if m1:
        side, qty_s, ticker = m1.group(1).upper(), m1.group(2), m1.group(3).upper()
        if ticker.split(".")[0] not in TICKER_STOPWORDS:
            return side, ticker, int(qty_s)

    m2 = re.search(r"\b(BUY|SELL)\s+([A-Za-z]{1,6}(?:\.[A-Za-z]{1,3})?)\s+(\d+)\b", text, re.I)
    if m2:
        side, ticker, qty_s = m2.group(1).upper(), m2.group(2).upper(), m2.group(3)
        if ticker.split(".")[0] not in TICKER_STOPWORDS:
            return side, ticker, int(qty_s)

    return None


class PaperTradingSkill(BaseSkill):
    name = "paper_trading"
    mode = "approval_gated_write"

    def _ledger_path(self, profile: "ProfileConfig") -> Path:
        return profile.data_dir / "skills" / "paper_trading" / "ledger.db"

    def execute_read(
        self,
        query: str,
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
    ) -> SkillResult:
        ledger = PaperTradingLedger(self._ledger_path(profile), acl_gate)
        q_upper = query.strip().upper()

        if any(k in q_upper for k in ("PORTFOLIO", "HOLDINGS", "BALANCE", "POSITIONS", "HISTORY", "FILLS")):
            cash = ledger.get_cash_balance()
            positions = ledger.get_positions()
            fills = ledger.get_fills(limit=5)
            pos_str = (
                ", ".join(f"{p['ticker']}:{p['quantity']}@${p['avg_cost']:.2f}" for p in positions)
                if positions
                else "none"
            )
            summary = (
                f"Cash: ${cash:,.2f} | Positions: {pos_str}\n"
                f"Recent fills: {len(fills)}"
            )
            return SkillResult(
                skill_name=self.name,
                status="ok",
                summary=summary,
                data={"cash_balance": cash, "positions": positions, "recent_fills": fills},
                simulated=False,
                proposed_actions=[],
            )

        parsed = _parse_order_command(query)
        if not parsed:
            return SkillResult(
                skill_name=self.name,
                status="error",
                summary=(
                    f"Could not parse paper-trade command '{query}'. "
                    "Use 'PORTFOLIO', 'BUY 5 AAPL', or 'SELL 2 MSFT'."
                ),
            )

        side, ticker, quantity = parsed
        if quantity <= 0:
            return SkillResult(
                skill_name=self.name,
                status="error",
                summary="Order quantity must be greater than 0.",
            )

        quote = lookup_single_quote(ticker)
        fill_price = float(quote["price"])
        is_sim = bool(quote["simulated"])
        notional = round(quantity * fill_price, 2)

        if side == "BUY":
            cash = ledger.get_cash_balance()
            if notional > cash:
                return SkillResult(
                    skill_name=self.name,
                    status="error",
                    summary=f"Insufficient cash for BUY {quantity} {ticker}: need ${notional:,.2f}, have ${cash:,.2f}.",
                    simulated=is_sim,
                )
        else:
            pos = ledger.get_position(ticker)
            held = pos["quantity"] if pos else 0
            if quantity > held:
                return SkillResult(
                    skill_name=self.name,
                    status="error",
                    summary=f"Insufficient holdings for SELL {quantity} {ticker}: only {held} shares held.",
                    simulated=is_sim,
                )

        # Exclude fill_price so revision loops within the same run collapse to one action_id
        action_id = hashlib.sha256(
            f"paper_trading:{side}:{ticker}:{quantity}".encode("utf-8")
        ).hexdigest()[:16]

        sim_note = " [SIMULATED]" if is_sim else ""
        label = f"Paper {side} {quantity} {ticker} @ ${fill_price:.2f} (${notional:,.2f}){sim_note}"
        payload = {
            "order_id": action_id,
            "side": side,
            "ticker": ticker,
            "quantity": quantity,
            "fill_price": fill_price,
            "notional_usd": notional,
            "price_is_simulated": is_sim,
        }

        return SkillResult(
            skill_name=self.name,
            status="ok",
            summary=f"Staged order (awaiting approval): {label}",
            data=payload,
            simulated=is_sim,
            proposed_actions=[
                ProposedSkillAction(
                    action_id=action_id,
                    skill=self.name,
                    label=label,
                    payload=payload,
                    requires_explicit_approval=True,
                )
            ],
        )

    def execute_approved_action(
        self,
        action: dict[str, Any],
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
        thread_id: str = "default",
    ) -> dict[str, Any]:
        payload = action.get("payload") or action
        base_order_id = str(payload.get("order_id") or action.get("action_id") or "")
        if not base_order_id:
            raise ValueError("Missing order_id for paper_trading execution.")

        # Scope ledger idempotency key by thread_id so future runs can place the same order again
        order_id = hashlib.sha256(
            f"{thread_id}:{base_order_id}".encode("utf-8")
        ).hexdigest()[:16]

        ledger = PaperTradingLedger(self._ledger_path(profile), acl_gate)
        receipt = ledger.execute_order(
            order_id=order_id,
            thread_id=thread_id,
            side=str(payload["side"]),
            ticker=str(payload["ticker"]),
            quantity=int(payload["quantity"]),
            fill_price=float(payload["fill_price"]),
            price_is_simulated=bool(payload.get("price_is_simulated", False)),
        )
        return {
            "type": f"skill:{self.name}",
            "path": str(self._ledger_path(profile)),
            **receipt,
        }