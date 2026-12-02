# stock_price

## Summary
Look up current stock quotes for valid ticker symbols (with [SIMULATED] offline fallback).

## Input Format
Comma- or space-separated stock ticker symbols, e.g. `NVDA` or `NVDA, AAPL, TCS.NS`.

## When to Use
Use when the user asks for current stock prices, share quotes, or equity valuations for specific companies or tickers.

## When Not to Use
Do not use for general company news, macroeconomic commentary, or currency exchange rates (use `currency_conversion`).

## Edge Cost & Limits
Read-only HTTP lookup with 4s timeout and deterministic offline fallback; < 60 tokens output, zero filesystem writes.

## Known Failure Modes
English words like BUY, SELL, USD, or AI are filtered out; offline/sandboxed runs return deterministic fallback prices marked `[SIMULATED]`.
