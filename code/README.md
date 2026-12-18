# CampaignIQ — HackerRank Orchestrate December 2026 Solution

Evidence-grounded, cutoff-aware, multimodal marketing budget decision agent and independent evaluator.

## Architecture

- **Read-Only Repository (`tools/repository.py`):** Parameterized, read-only SQLite URI access (`mode=ro`) across all 8 databases (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`) plus campaign briefs and path-validated local `media/`. Enforces `reported_on <= as_of`, `delivery_date <= as_of`, and `ad_limits.effective_on <= as_of`, deduplicating cumulative report snapshots without summing revisions.
- **Deterministic Metric Engine (`tools/metrics.py`):** Exact `Decimal` arithmetic distinguishing `confirmed`, `pending`, `unavailable`, `partial_window`, and `projected` states; measured zero (`0`) vs unobservable (`null`); unrounded inclusive `<=` / `>=` guardrail evaluation; count-level pooling (never averaging percentages/CPAs); net-value unit economics; one-event stress tests; forecasts; and future A/B test cost/deadline feasibility.
- **Multimodal & Comparison Engine (`tools/media.py`, `tools/comparisons.py`):** Decodes actual local `.jpg` images, multi-image carousels, and `.mp4` videos via Pillow + OpenCV (`CAP_PROP_POS_MSEC` timestamps + scene-change + requested playback windows), inspected by the configured VLM with SHA-256 content caching. Analyzes completed A/B comparisons across pooled arm deliveries and distinguishes multi-factor comparisons from isolated single-element tests.
- **Feasibility-First Budget Solver (`tools/optimizer.py`):** SciPy integer-cents MILP solver (`scipy.optimize.milp`) maximizing objective yield (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`) subject to total budget, shared scope capacities, active ad limits, remaining unit capacity, and mutually exclusive full-budget reservation rules where requested. Unsupported funds remain in `unallocated_budget_usd`.
- **Bounded LLM Orchestrator (`agent/orchestrator.py`, `agent/model_adapter.py`, `agent/validator.py`):** Explicit state machine (`INGEST -> RETRIEVE_BASE -> MODEL_INTENT -> TOOL_LOOP -> METRICS_AND_SOLVER -> MODEL_SYNTHESIS -> HARD_VALIDATE/REPAIR`) with JSONL runtime tracing, token/cost ledgering, checkpoint resume, and atomic UTF-8 LF CSV writing (`runtime/writer.py`).
- **Independent Evaluator (`evaluation/evaluator.py`, `evaluation/main.py`):** Requeries authoritative SQLite tables directly, checks schema, eligibility, shared caps, budget reconciliation, cutoff compliance, evidence provenance, comparison arm/pricing consistency, and runtime traces, outputting `evaluation/evaluation.md`.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r code/requirements.txt
```

Configure credentials via environment variables (see `code/.env.example`, never commit keys):

```bash
export LLM_PROVIDER=ollama
export LLM_MODEL=qwen3.5:4b
export VISION_MODEL=qwen3.5:4b
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_NUM_CTX=4096
export FALLBACK_PROVIDER=groq
export FALLBACK_MODEL=openai/gpt-oss-120b
export FALLBACK_VISION_MODEL=qwen/qwen3.8-27b
export GROQ_API_KEY=...
export MAX_COST_USD=0.00
```

## Reproducing Results

From the repository root:

```bash
# 1. Run unit, temporal, media, optimization, and mutation tests
python -m pytest code/tests -q

# 2. Run on the 37 sample requests and evaluate
python code/main.py --mode sample --dataset dataset --output sample_generated.csv
python code/evaluation/main.py --mode sample --predictions sample_generated.csv --run-id sample_run

# 3. Run all 500 scored requests (default output: ./output.csv)
python code/main.py

# 4. Run full independent evaluation
python code/evaluation/main.py --mode full --predictions output.csv --run-id full_run --require-live-traces
```

## Reproducibility & Nondeterminism Notes

- All metric calculations, guardrail checks, and budget allocations are 100% deterministic (`Decimal` + `scipy.optimize.milp`).
- LLM intent/synthesis and VLM media calls run with `temperature=0.0` and SHA-256 media caching, though minor provider-side phrasing nondeterminism can occur in `rationale` and `creative_recommendations_json`.
- Real API token counts, calls, and estimated costs for the submitted full run are recorded in `evaluation/usage_report.md`.
