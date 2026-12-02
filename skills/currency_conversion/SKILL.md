# currency_conversion

## Summary
Convert an amount between two 3-letter ISO currencies in a single compact line (with [SIMULATED] offline FX fallback).

## Input Format
`<AMOUNT> <FROM_CCY> to <TO_CCY>`, e.g. `100 USD to INR` or `250 EUR in GBP`.

## When to Use
Use when the user asks to convert currency amounts between ISO currency codes (USD, INR, EUR, GBP, JPY, SGD, AED).

## When Not to Use
Do not use for stock prices or crypto token valuations.

## Edge Cost & Limits
Read-only 1-line output (< 25 tokens), 3s HTTP timeout with deterministic offline FX table fallback, zero filesystem writes.

## Known Failure Modes
Unsupported currency codes or missing `<AMOUNT> <FROM> to <TO>` syntax return a compact format error.
