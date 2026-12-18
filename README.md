# CampaignIQ — HackerRank Orchestrate (December 2026)

**Are the Campaigns Working?** — An evidence-grounded, temporal-cutoff-aware, multimodal marketing budget decision agent and independent evaluator built for the **HackerRank Orchestrate December 2026** challenge.

Across **30 client campaigns** and **500 scored marketing requests**, CampaignIQ retrieves historical delivery, outcome, secondary-metric, A/B test, video-segment, and creative-asset evidence strictly bounded by each request's `as_of` cutoff date, optimizes budget allocations deterministically with integer-cents MILP, inspects local image/video creatives via VLM, and validates every decision with an independent SQLite-backed evaluator.

---

## Verified Results

| Check | Scope | Result | Notes |
|---|---|---|---|
| **Automated Test Suite** | `code/tests/` | **32 / 32 passed** | Unit, temporal cutoff, MILP, discrete bookings, media, comparisons, evaluator mutations, CSV contract, hybrid fallback |
| **Sample Benchmark** | 37 sample requests | **37 / 37 PASS** | 37/37 exact allocation matches and 37/37 unallocated budget matches vs `dataset/sample_output.csv` |
| **Full Scored Evaluation** | 500 scored requests | **500 / 500 PASS** | `REVIEW: 0`, `FAIL: 0` verified by `IndependentDataChecker` with live traces (`code/evaluation/evaluation.md`) |
| **Full-Run Token & Cost** | `full_run` (500 requests) | **\$0.0000 API spend** | 1,291 live model calls (`1,164` `ollama/qwen3.5:4b`, `79` `groq/qwen/qwen3.8-27b`, `48` `groq/openai/gpt-oss-120b`), 116 cache hits, 2,611,019 total tokens (`code/evaluation/usage_report.md`) |

---

## Architecture

- **Read-Only Evidence Repository ([`code/tools/repository.py`](code/tools/repository.py)):** Parameterized, read-only SQLite URI access (`mode=ro`) across all 8 databases (`ads`, `case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`), Markdown briefs, and path-validated local `media/`. Enforces `reported_on <= as_of`, `delivery_date <= as_of`, and `ad_limits.effective_on <= as_of`, deduplicating cumulative snapshots by latest report rather than summing revisions.
- **Deterministic Metric Engine ([`code/tools/metrics.py`](code/tools/metrics.py)):** End-to-end `Decimal` arithmetic preserving `confirmed`, `pending`, `unavailable`, `partial_window`, and `projected` states; distinguishing measured `0` from unobservable `null`; pooling counts before dividing; evaluating unrounded inclusive guardrails (`<=` / `>=`); and computing net-value unit economics, one-event stress tests, bounded cohort uncertainty, and A/B test cost/deadline feasibility.
- **Multimodal & Comparison Engine ([`code/tools/media.py`](code/tools/media.py), [`code/tools/comparisons.py`](code/tools/comparisons.py)):** Decodes local `.jpg` images, multi-image carousels, and `.mp4` videos via Pillow + OpenCV (`CAP_PROP_POS_MSEC` timestamps and requested playback windows) with SHA-256 content caching. Evaluates case-scoped A/B comparisons and distinguishes isolated creative tests from multi-factor comparisons.
- **Feasibility-First Budget Solver ([`code/tools/optimizer.py`](code/tools/optimizer.py)):** Integer-cents MILP solver (`scipy.optimize.milp`) maximizing `cost_per_outcome`, `max_confirmed_outcomes`, or `net_value` subject to total budget, shared scope caps, active ad limits, indivisible block bookings, and remaining unit capacities. Unsupported spend stays in `unallocated_budget_usd`.
- **Bounded LLM Orchestrator ([`code/agent/`](code/agent/)):** Explicit state machine (`INGEST -> RETRIEVE_BASE -> MODEL_INTENT -> TOOL_LOOP -> METRICS_AND_SOLVER -> MODEL_SYNTHESIS -> HARD_VALIDATE/REPAIR`) with hybrid local Ollama + free-tier Groq fallback (and optional Gemini/OpenAI/Anthropic support), hard validation, and bounded repair.
- **Runtime Ledger & Atomic Writer ([`code/runtime/`](code/runtime/)):** Per-case JSONL event tracing, token/cost accounting, checkpoint resume, and atomic UTF-8 LF CSV output writing.
- **Independent Evaluator ([`code/evaluation/evaluator.py`](code/evaluation/evaluator.py)):** Re-queries authoritative SQLite tables directly to verify output schema, eligibility, caps, budget reconciliation, cutoff compliance, evidence provenance, comparison pricing/arms, and runtime traces.

---

## Repository Structure

```text
.
├── AGENTS.md                       # Workspace & development transcript rules
├── problem_statement.md            # Official challenge specification & output contract
├── SUBMISSION.md                   # Packaging & submission checklist
├── agent_trace_instructions.md     # Coding-agent trace export guide
├── dataset/                        # Challenge CSVs, campaign briefs, 8 SQLite DBs, and media assets
└── code/                           # CampaignIQ runnable solution & evaluation suite
    ├── .env.example                # Environment configuration template (no secrets)
    ├── README.md                   # Solution-level documentation (packaged in code.zip)
    ├── requirements.txt            # Python dependencies
    ├── config.py                   # Runtime settings & model pricing table
    ├── models.py                   # Pydantic schemas & output data models
    ├── main.py                     # CLI entry point for sample & full runs
    ├── agent/                      # Orchestrator, model adapter, prompts, validator
    ├── tools/                      # Repository, metrics, media, comparisons, MILP optimizer
    ├── runtime/                    # Tracing, token/cost ledger, atomic CSV writer
    ├── evaluation/                 # Independent evaluator, evaluation.md, usage_report.md
    ├── tests/                      # Pytest suite (32 tests)
    └── docs/                       # Data contract, implementation status, interview notes
```

> **Note:** Local `.env` files, virtual environments (`.venv/`), runtime caches (`code/.cache/`), raw traces (`code/traces/`), local `log.txt`, generated `output.csv`, and submission `.zip` archives are excluded via `.gitignore` and never committed.

---

## Setup

1. **Create and activate a Python 3.11+ virtual environment:**

   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   python -m pip install -r code/requirements.txt
   ```

3. **Configure environment variables** (copy [`code/.env.example`](code/.env.example) to `code/.env` or export in your shell — never commit `code/.env`):

   ```bash
   LLM_PROVIDER=ollama
   LLM_MODEL=qwen3.5:4b
   VISION_MODEL=qwen3.5:4b
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_NUM_CTX=4096
   FALLBACK_PROVIDER=groq
   FALLBACK_MODEL=openai/gpt-oss-120b
   FALLBACK_VISION_MODEL=qwen/qwen3.8-27b
   GROQ_API_KEY=<your-groq-key-if-using-fallback>
   MAX_COST_USD=0.00
   ```

---

## Usage & Reproduction

Run all commands from the repository root:

```bash
# 1. Run the automated test suite (32 tests)
python -m pytest code/tests -q

# 2. Run on the 37 sample requests and evaluate against dataset/sample_output.csv
python code/main.py --mode sample --dataset dataset --output sample_generated.csv
python code/evaluation/main.py --mode sample --predictions sample_generated.csv --run-id sample_run

# 3. Generate output.csv for all 500 scored requests
python code/main.py

# 4. Run full independent evaluation (writes code/evaluation/evaluation.md & usage_report.md)
python code/evaluation/main.py --mode full --predictions output.csv --run-id full_run --require-live-traces
```

See [`code/README.md`](code/README.md), [`code/docs/interview_notes.md`](code/docs/interview_notes.md), and [`problem_statement.md`](problem_statement.md) for full details on reproducibility, metrics, and evaluation reports.
