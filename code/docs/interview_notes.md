# CampaignIQ — Technical Architecture & Interview Notes

## 1. Problem Formulation & Core Guarantees

CampaignIQ is an evidence-grounded, temporal-cutoff-aware marketing budget decision agent over 8 read-only SQLite databases (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`), campaign Markdown briefs, and 88 local `.jpg`/`.mp4` creative assets.

Every optimization decision obeys strict deterministic guarantees before any natural-language synthesis occurs:
1. **Temporal Leakage Prevention (`tools/repository.py`):** All SQLite reads open via URI `mode=ro` and filter `delivery_date <= as_of`, `reported_on <= as_of`, `ad_limits.effective_on <= as_of`, and visible A/B test dates `<= as_of`. Cumulative report snapshots are deduplicated by latest `reported_on <= as_of` (never summing revision rows).
2. **Exact Arithmetic & Guardrail Semantics (`tools/metrics.py`):** Uses `Decimal` end-to-end; preserves `confirmed`, `pending`, `unavailable`, `partial_window`, and `projected` states; distinguishes measured `0` from unobservable `null`; pools counts prior to dividing (never averaging percentages or CPAs); and evaluates secondary guardrails (`<=` / `>=`) on unrounded exact fractions.
3. **Deterministic Budget Solver (`tools/optimizer.py`):** Integer-cents `scipy.optimize.milp` solves `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` objectives under total budget, shared scope capacity caps, active ad limits, remaining unit capacity, and mutually exclusive full-budget reservation rules where requested. Any unsupported budget stays in `unallocated_budget_usd`.

## 2. Zero-Cost Hybrid Inference Architecture (`$0.00` Spend)

Designed specifically to execute reliably on local 6GB VRAM hardware (NVIDIA RTX 4050) without incurring cloud API charges:
- **Primary Engine (`ollama/qwen3.5:4b`):** Local Ollama handles reasoning, structured JSON generation, and multimodal vision (`format: "json"`, `think: False`, `OLLAMA_NUM_CTX=4096`, `keep_alive="30m"`, `max_workers=1`, dynamic `safe_predict` clamping inside 4096 context, `repeat_penalty=1.08`).
- **Selective Free-Tier Fallback (`groq`):** Configured with `openai/gpt-oss-120b` (primary fallback) and `qwen/qwen3.8-27b` (secondary vision/text fallback), governed by a sliding-window `GroqQuotaPacer` (6,800 TPM / 28 RPM), per-model 429 cooldown tracking (`65s` RPM / `1200s` TPD), and a strict `_guard_zero_spend_policy` blocking any model with non-zero pricing when `MAX_COST_USD=0.00`.
- **Creative Caching & Checkpointing:** Video frames (`CAP_PROP_POS_MSEC`) and images are decoded locally (capped at 4 frames / `max_side=640`), hashed via SHA-256 into `code/.cache/media/`, and reused across cases (`71` cache hits in the full run). Completed case plans checkpoint atomically under `code/.cache/checkpoints/<run_id>/`, with resumable `usage.jsonl` ledgers.

## 3. Generalized Failure Analysis & Fixes During Development

All issues discovered during live runs were resolved at the architecture/prompt layer with zero case-specific hardcoding:
- **Context Budget & Token Bloat:** Trimmed intent/synthesis JSON payloads to fit comfortably within Ollama's 4096-token budget, stripped empty-arg bloat from `compute_stress_test`, and dynamically clamped `num_predict`.
- **Schema Coercion & Prompt Key Filtering:** Unwrapped single-dict JSON arrays returned under local JSON mode (`model_adapter.py`), normalized `"None"`/`"null"` comparison placeholders, and filtered internal prompt wrapper key names from accidental `source_id` citations — cutting initial hard-validation failure rate sharply across cases.
- **Priority 1–5 Independent Audit Remediation (`v1.6` Prompts & Deterministic Engine):**
  - **Fixed Indivisible Bookings (`metrics.py`, `optimizer.py`):** Supported latest effective/published signed indivisible block pricing (`ad_limit_reason`, `is_indivisible_block`) for `max_confirmed_outcomes` (`floor(quote * historical_outcomes / historical_spend)`) in addition to `net_value`, booking at most one complete block while enforcing secondary guardrails.
  - **Signed Net Value (`metrics.py`):** Parsed active `ad_limits.reason` signed contribution rates, rejected future/provisional terms, and subtracted per-order incentives and reservation price to maximize positive projected net contribution.
  - **Experiment Economics (`metrics.py`, `orchestrator.py`, `validator.py`):** Computed `estimated_cost_usd` (both arms + setup/one-time fee), `available_for_test_usd`, and `fits_budget` against post-allocation `unallocated_budget_usd`.
  - **Bounded Cohort Uncertainty & Copy/Visual Compliance (`metrics.py`):** Computed worst-case guardrail bounds over fixed cohort denominators with unresolved counts without fabricating confirmed rates, verified ad copy language (`es-US` etc.), and checked locked creative visual locations.
  - **Case-Scoped Evidence & Comparisons (`orchestrator.py`, `evaluator.py`, `prompts.py`):** Eliminated cross-case `ab_tests` contamination (`extra_delivery_ids=None`, reducing `out_of_case_ab_tests` from `209` to `0` across all 500 cases) and strengthened `IndependentDataChecker` across all 5 categories.
- **Greedy Repeat Loops & Repair Grounding:** Added `repeat_penalty=1.08` + `temperature=0.15` on Ollama retry attempts and included compact `evidence_rows` in `repair_ctx` + schema definitions in `REPAIR_SYSTEM_PROMPT`.

## 4. Verified Results

- **Automated Test Suite (`pytest code/tests`):** **32/32 passing** (covering metrics, temporal cutoffs, MILP optimizer, discrete bookings, bounded uncertainty, multimodal media/comparisons, evaluator mutation checks, CSV contract, and hybrid fallback/unwrapping).
- **Live Sample Benchmark (`sample_live_v2`, 37 requests):** **37/37 PASS** (`fail=0`), **37/37 exact allocation matches**, **37/37 unallocated budget matches** against `dataset/sample_output.csv`, **\$0.0000** cost (190 calls: 167 Ollama, 20 `qwen/qwen3.8-27b`, 3 `openai/gpt-oss-120b`, 15 cache hits).
- **Live Scored Run (`full_run`, 500 requests, Post-Audit Remediation):** Preserved `201` unaffected pre-audit checkpoints and re-ran all `299` audit-impacted requests (`298` evaluator failures on `backup_v1/output.csv` + `case_639`). Achieved **500/500 PASS** (`REVIEW=0`, `FAIL=0`, `out_of_case_ab_tests=0`) under strengthened SQLite + trace verification (`code/evaluation/main.py --mode full --require-live-traces`), `1,291` model calls (`1,164` `ollama/qwen3.5:4b`, `79` `groq/qwen/qwen3.8-27b`, `48` `groq/openai/gpt-oss-120b`), `116` cache hits, `2,611,019` total tokens, **\$0.0000** total API expenditure (`output.csv` SHA-256 `90303fc09dfb7b70bb176441b3c8a1c0122e7e3c0ff608bc94c7313fd99a3ae1`).
- **Remaining Edge Observations Noted:**
  - `case_88` reads test pricing from `ad_limits.reason` and asks about a January 31 deadline; `extract_question_test_pricing` parses request text rather than `ad_limits.reason`, so its two bookings are optimal (`$81 + $68`, `$17` unallocated) while its proposed test retained an LLM `$300.0` estimate and qualitative deadline rule.
  - Free-text rationales on `case_639` and `case_643` retain minor phrasing quirks alongside their exact structured empty allocations (`unalloc=$150` / `unalloc=$140`).
