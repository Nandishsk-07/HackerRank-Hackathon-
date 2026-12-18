# CampaignIQ Token Usage and Cost Report

- **Run ID:** `full_run`
- **Mode:** `full`
- **Requests in Run:** 500
- **Output CSV SHA-256:** `90303fc09dfb7b70bb176441b3c8a1c0122e7e3c0ff608bc94c7313fd99a3ae1`
- **Total Live Model Calls:** 1291
- **Media/Tool Cache Hits:** 116

## Overall Totals

| Metric | Value |
|---|---|
| Total Input Tokens | 2,074,314 |
| Total Output Tokens | 536,705 |
| Total Tokens | 2,611,019 |
| Average Tokens per Request | 5,222.04 |
| Estimated Total Cost (USD) | $0.0000 |
| Estimated Cost per Request (USD) | $0.000000 |

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) | Pricing Source |
|---|---|---:|---:|---:|---:|---:|---|
| ollama | `qwen3.5:4b` | 1164 | 1,895,086 | 473,589 | 2,368,675 | $0.0000 | Local Ollama inference on participant RTX 4050 GPU ($0 API spend) (2026-12) |
| groq | `qwen/qwen3.8-27b` | 79 | 119,248 | 39,515 | 158,763 | $0.0000 | Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota) (2026-12) |
| groq | `openai/gpt-oss-120b` | 48 | 59,980 | 23,601 | 83,581 | $0.0000 | Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota) (2026-12) |

## Pricing & Accounting Notes

- All token counts come directly from provider API response metadata recorded in the run usage ledger.
- Retry, repair, vision, and semantic-judge calls belonging to this run are included when executed.
- Models without verified pricing in `config.MODEL_PRICING_PER_1M` are reported as `unavailable` rather than `$0`.
