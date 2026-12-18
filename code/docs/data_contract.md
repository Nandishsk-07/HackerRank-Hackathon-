# CampaignIQ Data Contract (`dataset/`)

Verified against repository checkout commit `44cc3a7d4938176de59dc28420d9ce95839f380a`.

## 1. File Inventory

- `marketing_requests.csv`: 500 scored requests (`case_id` unique across all 500 rows, spanning 30 campaigns `campaign_01`..`campaign_30`).
- `sample_marketing_requests.csv`: 37 development requests (`case_id` unique, disjoint from scored IDs; 537 total distinct `case_id`s across both CSVs).
- `sample_output.csv`: 37 worked sample plans for offline evaluation/testing only (strictly isolated from scored inference).
- `output.csv`: Blank submission header template (never modified in `dataset/`).
- `campaign_briefs/*.md`: 30 Markdown briefs (`<brand>.md`) keyed via `campaign_id` in the brief text (`**Campaign ID** \`campaign_XX\``).
- `media/`: 39 subdirectories containing 60 `.jpg` images and 28 `.mp4` videos.
- 8 read-only SQLite databases: `ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`.

## 2. Request CSV Schema

Header (exact for both `marketing_requests.csv` and `sample_marketing_requests.csv`):
`case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct`

- `objective` enum in dataset: `cost_per_outcome` (418 scored), `net_value` (52 scored), `max_confirmed_outcomes` (30 scored).
- `secondary_operator` enum in dataset: `<=`, `>=`.
- `outcome_value_usd` / `incentive_cost_usd`: empty string `""` when absent (not zero!). Populated on 36 / 10 `net_value` rows respectively; remaining `net_value` rows specify per-ad signed contribution terms in `question` text.
- Temporal distinction:
  - `as_of` (`YYYY-MM-DD`): hard historical cutoff for all evidence queries. No record with `reported_on > as_of` or `delivery_date > as_of` may enter model context or decision math.
  - `decision_deadline` (`YYYY-MM-DD`): deadline for action / future test result settlement; never exposes future data.

## 3. SQLite Schemas & Relational Join Chain

Logical join chain:
`request.case_id` → `case_scopes.case_id` → `scope_id` → `delivery_report.scope_id` → `delivery_id` → `outcome_reports.delivery_id`, `secondary_reports.delivery_id`, `video_segment_metrics.delivery_id`, `ab_tests.delivery_id`.
`delivery_report.ad_id` → `ads.ad_id` (`ads.campaign_id`, `ads.ad_source`).
`(scope_id, ad_id)` → `ad_limits.(scope_id, ad_id)`.
`request.campaign_id` → `campaign_briefs/*.md` (parsed by `**Campaign ID**`).

### 3.1 `ads.sqlite` (`ads`, 221 rows)
- Columns: `ad_id` (PK, TEXT), `campaign_id` (TEXT), `ad_copy` (TEXT nullable), `cta` (TEXT nullable), `media_path` (TEXT, default `''`), `ad_source` (TEXT: `campaign`=207, `peer`=14), `brand` (TEXT).
- Notes:
  - 8 ads have empty `media_path` (text-only ads).
  - Multi-image carousels store newline-separated (`\n`) relative paths under `dataset/` in `media_path` (6 ads: `ad_33`, `ad_36`, `ad_103`, `ad_104`, `ad_106`, `ad_153`). All resolved paths must stay within `dataset/`.
  - Only `ad_source = 'campaign'` (matching `request.campaign_id`) may receive allocations; `ad_source = 'peer'` must never be funded.

### 3.2 `case_scopes.sqlite` (`case_scopes`, 1,239 rows)
- Columns: `scope_id` (PK, TEXT), `case_id` (TEXT nullable), `country` (TEXT), `region` (TEXT nullable), `audience` (TEXT), `platform` (TEXT), `channel` (TEXT), `device` (TEXT nullable), `os` (TEXT nullable), `language` (TEXT nullable), `age_band` (TEXT nullable), `eligible` (INTEGER nullable: `1`=726, `0`=468, `NULL`=45), `max_spend_usd` (REAL nullable; 80 rows have `eligible=1` and `max_spend_usd IS NULL`, meaning no scope-level spend cap beyond request budget / ad limits).
- Notes:
  - All 45 rows with `case_id IS NULL` (and `eligible IS NULL`) belong to `peer` ad deliveries.
  - Never group merely by `region`/city; two `scope_id`s in the same city can differ by `audience`, `os`, `device`, `language`, or `eligible` status.

### 3.3 `delivery_report.sqlite` (`delivery_report`, 2,155 rows)
- Columns: `delivery_id` (PK, TEXT), `scope_id` (TEXT), `delivery_date` (TEXT `YYYY-MM-DD`), `impressions` (INTEGER), `clicks` (INTEGER), `interactions` (INTEGER nullable), `video_starts` (INTEGER nullable), `spend_usd` (REAL, always > 0), `ad_id` (TEXT).
- Temporal filter: `delivery_date <= as_of`.
- Aggregation rule: One `(ad_id, scope_id)` may have multiple `delivery_id`s across dates/cohorts; sum `spend_usd` across distinct `delivery_id`s before joining 1-to-many reports so spend is never multiplied.

### 3.4 `outcome_reports.sqlite` (`outcome_reports`, 4,571 rows)
- Columns: `report_id` (PK, TEXT), `delivery_id` (TEXT), `event` (TEXT), `stage` (TEXT: `funnel`=2,289, `outcome`=2,282), `count` (INTEGER nullable; 62 rows NULL), `reported_on` (TEXT), `settles_on` (TEXT nullable; 62 rows non-NULL, exclusively when `count IS NULL`), `measurement_definition` (TEXT nullable).
- Snapshot & cutoff semantics:
  - Filter strictly `reported_on <= as_of`. (Dataset contains 54 rows where `reported_on > case as_of`.)
  - Multiple snapshots for `(delivery_id, event)` are **cumulative replacements** ("Signed review replacing the cumulative snapshot" / "Final unique qualifying outcomes after reconciliation"), NOT additive increments.
  - Select the single row with the maximum `reported_on <= as_of` per `(delivery_id, event)` (zero ties exist in dataset; tie-break by `report_id` if ever needed).
  - Status mapping:
    - `count IS NULL` (and `settles_on` present) or `measurement_definition` states reconciliation pending/open -> `pending`.
    - `measurement_definition` states partial export / incomplete / partial day -> `partial_window`.
    - `count IS NOT NULL` on a `stage='outcome'` report matching `request.success_event` without pending/partial caveats -> `confirmed`.
    - No visible row for `request.success_event` -> `unavailable`.

### 3.5 `secondary_reports.sqlite` (`secondary_reports`, 2,193 rows)
- Columns: `report_id` (PK, TEXT), `delivery_id` (TEXT), `metric` (TEXT), `numerator` (INTEGER nullable; 77 rows NULL), `denominator` (INTEGER nullable; 77 rows NULL, 0 rows equal to 0), `window_days` (INTEGER), `reported_on` (TEXT), `settles_on` (TEXT nullable; 77 rows non-NULL, exclusively when `numerator IS NULL`).
- Snapshot & cutoff semantics:
  - Filter strictly `reported_on <= as_of`. (Dataset contains 71 rows where `reported_on > case as_of`.)
  - Multiple snapshots for `(delivery_id, metric)` are cumulative replacements; take the latest `reported_on <= as_of`.
  - Status mapping:
    - `numerator IS NULL` or `denominator IS NULL` -> `pending` (if `settles_on` present or row indicates open review) else `unavailable`; `value = null`, `meets_limit = null`.
    - `denominator == 0` -> `unavailable`; `value = null`, `meets_limit = null`.
    - Settled `numerator >= 0` and `denominator > 0` -> `confirmed`; rate = `100 * numerator / denominator` (unrounded for exact comparison against `secondary_limit_pct` using `<=` or `>=`). `numerator == 0` with `denominator > 0` yields `0.0` (measured zero).
  - Pooling across deliveries for the same `(ad_id, scope_id)`: only pool settled compatible cohorts (`sum(numerator) / sum(denominator) * 100`). If any delivery in the candidate's active cohort for the requested metric is pending/unavailable (and no superseding settled cohort replaces it), keep pending status transparent rather than silently ignoring missing data.

### 3.6 `ad_limits.sqlite` (`ad_limits`, 792 rows)
- Columns: `limit_id` (PK, TEXT), `scope_id` (TEXT), `ad_id` (TEXT), `max_spend_usd` (REAL, non-null), `remaining_capacity` (INTEGER nullable; 18 rows non-null: 1 positive, 17 zero), `effective_on` (TEXT), `reported_on` (TEXT), `reason` (TEXT).
- Temporal semantics:
  - Visible limits: `reported_on <= as_of`.
  - Currently active limit at `as_of`: latest row with `reported_on <= as_of AND effective_on <= as_of` (ordered by `effective_on DESC, reported_on DESC`).
  - Future-effective visible rows (`reported_on <= as_of AND effective_on > as_of`) represent scheduled future releases (e.g. "Next release...") and must NOT relax today's cap, though they inform "what would change the plan".

### 3.7 `ab_tests.sqlite` (`ab_tests`, 210 rows; 98 `comparison_id`s)
- Columns: `comparison_id` (PK1, TEXT), `arm_id` (PK2, TEXT), `delivery_id` (PK3, TEXT), `assignment_method` (TEXT), `changed_element` (TEXT), `held_fixed` (TEXT), `reported_on` (TEXT).
- Structure: Every `comparison_id` has 2 arms (`arm_01`, `arm_02`); an arm can span 1 or multiple `delivery_id`s (pool deliveries within an arm by summing spend/outcomes/numerators/denominators).
- Temporal filter: `reported_on <= as_of`, and underlying delivery/outcome/secondary reports must also satisfy `<= as_of`.

### 3.8 `video_segment_metrics.sqlite` (`video_segment_metrics`, 594 rows)
- Columns: `segment_report_id` (PK, TEXT), `delivery_id` (TEXT), `segment_start_ms` (INTEGER), `segment_end_ms` (INTEGER), `playbacks_at_start` (INTEGER), `playbacks_at_end` (INTEGER), `cta_clicks` (INTEGER), `reported_on` (TEXT).
- Temporal filter: `reported_on <= as_of`.
- Timestamps (`segment_start_ms`, `segment_end_ms`) are measured from the start of the linked original `.mp4` asset.
- CTA rate per 100 playbacks at segment start = `100 * cta_clicks / playbacks_at_start` (when `playbacks_at_start > 0`).

## 4. Published Output Contract (`output.csv`)

Exact header:
`case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`

- UTF-8, LF line endings, compact single-line JSON arrays (`[]` when empty), no `NaN`/`Infinity`, `null` for unknown/pending, numeric `0` for measured zero.
- `unallocated_budget_usd = budget_usd - sum(allocations_json.allocation_usd)` (never subtract proposed future test costs).
