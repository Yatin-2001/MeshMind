"""Private SQLite ledger for paper_trading (cash, weighted-average positions, idempotent fills)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

from core.fs_acl import WriteAccessGate
from core.sqlite_factory import open_sqlite

INITIAL_CASH_USD = 100_000.00

LEDGER_SCHEMA = """
CREATE TABLE IF NOT EXISTS account (
    account_id INTEGER PRIMARY KEY CHECK (account_id = 1),
    cash_balance REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    ticker TEXT PRIMARY KEY,
    quantity INTEGER NOT NULL CHECK (quantity >= 0),
    avg_cost REAL NOT NULL CHECK (avg_cost >= 0.0)
);

CREATE TABLE IF NOT EXISTS fills (
    order_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    ticker TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    fill_price REAL NOT NULL,
    realized_pnl REAL NOT NULL DEFAULT 0.0,
    price_is_simulated INTEGER NOT NULL DEFAULT 0,
    filled_at INTEGER NOT NULL
);
"""


class PaperTradingLedger:
    """ACL-protected SQLite ledger storing paper-trading state under data/skills/paper_trading/."""

    def __init__(self, db_path: Path, acl_gate: WriteAccessGate) -> None:
        self.db_path = db_path
        self.acl_gate = acl_gate
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.acl_gate.assert_write_allowed("skill:paper_trading", self.db_path)
        return open_sqlite(self.db_path, check_same_thread=False)

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(LEDGER_SCHEMA)
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO account (account_id, cash_balance) VALUES (1, ?)",
                    (INITIAL_CASH_USD,),
                )
        finally:
            conn.close()

    def get_cash_balance(self) -> float:
        conn = self._connect()
        try:
            row = conn.execute("SELECT cash_balance FROM account WHERE account_id = 1").fetchone()
            return round(float(row["cash_balance"]), 2) if row else INITIAL_CASH_USD
        finally:
            conn.close()

    def get_positions(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT ticker, quantity, avg_cost FROM positions WHERE quantity > 0 ORDER BY ticker ASC"
            ).fetchall()
            return [
                {
                    "ticker": r["ticker"],
                    "quantity": int(r["quantity"]),
                    "avg_cost": round(float(r["avg_cost"]), 4),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def get_position(self, ticker: str) -> dict[str, Any] | None:
        clean = ticker.upper().strip()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT ticker, quantity, avg_cost FROM positions WHERE ticker = ? AND quantity > 0",
                (clean,),
            ).fetchone()
            if not row:
                return None
            return {
                "ticker": row["ticker"],
                "quantity": int(row["quantity"]),
                "avg_cost": round(float(row["avg_cost"]), 4),
            }
        finally:
            conn.close()

    def get_fills(self, limit: int = 10) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT order_id, thread_id, side, ticker, quantity, fill_price,
                       realized_pnl, price_is_simulated, filled_at
                FROM fills
                ORDER BY filled_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                {
                    "order_id": r["order_id"],
                    "thread_id": r["thread_id"],
                    "side": r["side"],
                    "ticker": r["ticker"],
                    "quantity": int(r["quantity"]),
                    "fill_price": round(float(r["fill_price"]), 2),
                    "realized_pnl": round(float(r["realized_pnl"]), 2),
                    "price_is_simulated": bool(r["price_is_simulated"]),
                    "filled_at": int(r["filled_at"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def execute_order(
        self,
        *,
        order_id: str,
        thread_id: str,
        side: str,
        ticker: str,
        quantity: int,
        fill_price: float,
        price_is_simulated: bool = False,
    ) -> dict[str, Any]:
        """Atomically execute a BUY or SELL order with idempotency protection on order_id."""
        side_u = side.upper().strip()
        ticker_u = ticker.upper().strip()
        if side_u not in {"BUY", "SELL"}:
            raise ValueError(f"Invalid order side: {side}")
        if quantity <= 0:
            raise ValueError("Order quantity must be > 0")
        if fill_price <= 0:
            raise ValueError("Fill price must be > 0")

        conn = self._connect()
        try:
            with conn:
                existing = conn.execute(
                    "SELECT * FROM fills WHERE order_id = ?", (order_id,)
                ).fetchone()
                if existing:
                    return {
                        "status": "already_filled",
                        "duplicate_prevented": True,
                        "order_id": order_id,
                        "side": existing["side"],
                        "ticker": existing["ticker"],
                        "quantity": int(existing["quantity"]),
                        "fill_price": round(float(existing["fill_price"]), 2),
                        "realized_pnl": round(float(existing["realized_pnl"]), 2),
                    }

                cash_row = conn.execute(
                    "SELECT cash_balance FROM account WHERE account_id = 1"
                ).fetchone()
                cash = float(cash_row["cash_balance"]) if cash_row else INITIAL_CASH_USD

                pos_row = conn.execute(
                    "SELECT quantity, avg_cost FROM positions WHERE ticker = ?", (ticker_u,)
                ).fetchone()
                held_qty = int(pos_row["quantity"]) if pos_row else 0
                old_avg = float(pos_row["avg_cost"]) if pos_row else 0.0

                notional = round(quantity * fill_price, 4)
                realized_pnl = 0.0

                if side_u == "BUY":
                    if notional > cash + 1e-6:
                        raise ValueError(
                            f"Insufficient cash: need ${notional:,.2f}, available ${cash:,.2f}."
                        )
                    new_cash = round(cash - notional, 4)
                    new_qty = held_qty + quantity
                    new_avg = round(
                        ((held_qty * old_avg) + (quantity * fill_price)) / new_qty, 6
                    )
                    conn.execute(
                        "UPDATE account SET cash_balance = ? WHERE account_id = 1", (new_cash,)
                    )
                    conn.execute(
                        """
                        INSERT INTO positions (ticker, quantity, avg_cost)
                        VALUES (?, ?, ?)
                        ON CONFLICT(ticker) DO UPDATE SET
                            quantity = excluded.quantity,
                            avg_cost = excluded.avg_cost
                        """,
                        (ticker_u, new_qty, new_avg),
                    )
                else:
                    if quantity > held_qty:
                        raise ValueError(
                            f"Cannot sell {quantity} {ticker_u}: only {held_qty} shares held."
                        )
                    realized_pnl = round((fill_price - old_avg) * quantity, 4)
                    new_cash = round(cash + notional, 4)
                    new_qty = held_qty - quantity
                    conn.execute(
                        "UPDATE account SET cash_balance = ? WHERE account_id = 1", (new_cash,)
                    )
                    if new_qty == 0:
                        conn.execute("DELETE FROM positions WHERE ticker = ?", (ticker_u,))
                    else:
                        conn.execute(
                            "UPDATE positions SET quantity = ? WHERE ticker = ?",
                            (new_qty, ticker_u),
                        )

                conn.execute(
                    """
                    INSERT INTO fills (
                        order_id, thread_id, side, ticker, quantity, fill_price,
                        realized_pnl, price_is_simulated, filled_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        thread_id,
                        side_u,
                        ticker_u,
                        quantity,
                        round(fill_price, 4),
                        realized_pnl,
                        1 if price_is_simulated else 0,
                        int(time.time()),
                    ),
                )

            return {
                "status": "filled",
                "duplicate_prevented": False,
                "order_id": order_id,
                "side": side_u,
                "ticker": ticker_u,
                "quantity": quantity,
                "fill_price": round(fill_price, 2),
                "realized_pnl": round(realized_pnl, 2),
                "cash_balance": round(new_cash, 2),
                "price_is_simulated": price_is_simulated,
            }
        finally:
            conn.close()
