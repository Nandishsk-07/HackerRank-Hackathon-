# CampaignIQ Token Usage and Cost Report

- **Run ID:** `sample_live_v2`
- **Mode:** `sample`
- **Requests in Run:** 37
- **Output CSV SHA-256:** `3c64781144cfd6f1ff5ce4c90382e2f6f9ab8285209c60850855430316b0e384`
- **Total Live Model Calls:** 190
- **Media/Tool Cache Hits:** 15

## Overall Totals

| Metric | Value |
|---|---|
| Total Input Tokens | 439,026 |
| Total Output Tokens | 82,166 |
| Total Tokens | 521,192 |
| Average Tokens per Request | 14,086.27 |
| Estimated Total Cost (USD) | $0.0000 |
| Estimated Cost per Request (USD) | $0.000000 |

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) | Pricing Source |
|---|---|---:|---:|---:|---:|---:|---|
| ollama | `qwen3.5:4b` | 167 | 400,751 | 70,273 | 471,024 | $0.0000 | Local Ollama inference on participant RTX 4050 GPU ($0 API spend) (2026-12) |
| groq | `qwen/qwen3.8-27b` | 20 | 35,133 | 10,440 | 45,573 | $0.0000 | Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota) (2026-12) |
| groq | `openai/gpt-oss-120b` | 3 | 3,142 | 1,453 | 4,595 | $0.0000 | Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota) (2026-12) |

## Pricing & Accounting Notes

- All token counts come directly from provider API response metadata recorded in the run usage ledger.
- Retry, repair, vision, and semantic-judge calls belonging to this run are included when executed.
- Models without verified pricing in `config.MODEL_PRICING_PER_1M` are reported as `unavailable` rather than `$0`.
