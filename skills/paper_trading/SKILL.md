# paper_trading

## Summary
Query paper-trading portfolio/history or prepare approval-gated BUY/SELL orders in an isolated SQLite ledger.

## Input Format
`PORTFOLIO`, `HISTORY`, `BUY <QTY> <TICKER>`, `BUY <TICKER> <QTY>`, `SELL <QTY> <TICKER>`, or `SELL <TICKER> <QTY>`.

## When to Use
Use when the user asks to view their paper-trading portfolio/balance/fills or prepare a simulated BUY or SELL stock order.

## When Not to Use
Do not use when the user only wants a live stock price quote without trading (use `stock_price`).

## Edge Cost & Limits
Read phase performs zero DB writes and returns a 2-3 line summary plus an explicit approval action; ledger writes occur only after human approval inside `data/skills/paper_trading/ledger.db`.

## Known Failure Modes
Insufficient cash on BUY, overselling beyond held shares on SELL, or invalid ticker/quantity syntax returns an error before reaching the approval gate.
