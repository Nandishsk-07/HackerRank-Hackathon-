"""Typed domain, evidence, solver, and output contract models for CampaignIQ."""

from __future__ import annotations

import json
import math
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ObjectiveType(str, Enum):
    COST_PER_OUTCOME = "cost_per_outcome"
    MAX_CONFIRMED_OUTCOMES = "max_confirmed_outcomes"
    NET_VALUE = "net_value"


class SecondaryOperator(str, Enum):
    LTE = "<="
    GTE = ">="


class MetricStatus(str, Enum):
    CONFIRMED = "confirmed"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"
    PARTIAL_WINDOW = "partial_window"
    PROJECTED = "projected"


class ComparisonStatus(str, Enum):
    ANALYZED = "analyzed"
    PROPOSED = "proposed"


# --- Ingestion & Database Record Models ---


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: ObjectiveType
    success_event: str
    outcome_value_usd: Optional[Decimal] = None
    incentive_cost_usd: Optional[Decimal] = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal


class CampaignBrief(BaseModel):
    campaign_id: str
    title: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: Optional[Decimal] = None
    testing_allowance_usd: Optional[Decimal] = None
    decision_deadline_text: str = ""
    raw_text: str
    source_file: str


class CaseScope(BaseModel):
    scope_id: str
    case_id: Optional[str] = None
    country: str
    region: Optional[str] = None
    audience: str
    platform: str
    channel: str
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[bool] = None
    max_spend_usd: Optional[Decimal] = None


class AdCreative(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    media_path: str = ""
    media_paths: list[str] = Field(default_factory=list)
    ad_source: str  # "campaign" | "peer"
    brand: str


class DeliveryRecord(BaseModel):
    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int
    clicks: int
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: Decimal
    ad_id: str


class OutcomeReport(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: str  # "outcome" | "funnel"
    count: Optional[int] = None
    reported_on: date
    settles_on: Optional[date] = None
    measurement_definition: Optional[str] = None


class SecondaryReport(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: int
    reported_on: date
    settles_on: Optional[date] = None


class AdLimit(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Decimal
    remaining_capacity: Optional[int] = None
    effective_on: date
    reported_on: date
    reason: str


class AbTestArmRow(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


class VideoSegmentMetric(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int] = None
    reported_on: date


# --- Computed Candidate & Metric Models ---


class PrimaryMetricCalc(BaseModel):
    name: str
    value: Optional[Decimal] = None
    unit: str
    status: MetricStatus
    raw_spend_usd: Decimal = Decimal("0")
    raw_qualifying_outcomes: Optional[int] = None
    note: str = ""


class SecondaryMetricCalc(BaseModel):
    name: str
    value: Optional[Decimal] = None
    unit: str = "percent"
    status: MetricStatus
    operator: SecondaryOperator
    limit: Decimal
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    note: str = ""


class CandidateEvaluation(BaseModel):
    ad_variant_id: str
    scope_id: str
    ad_source: str
    scope_eligible: Optional[bool] = None
    is_eligible_for_funding: bool = False
    exclusion_reasons: list[str] = Field(default_factory=list)
    spend_usd: Decimal = Decimal("0")
    qualifying_outcomes: Optional[int] = None
    outcome_status: MetricStatus = MetricStatus.UNAVAILABLE
    primary: PrimaryMetricCalc
    secondary: SecondaryMetricCalc
    scope_max_spend_usd: Optional[Decimal] = None
    ad_max_spend_usd: Optional[Decimal] = None
    ad_remaining_capacity: Optional[int] = None
    effective_cap_usd: Optional[Decimal] = None
    active_limit_id: Optional[str] = None
    ad_limit_reason: Optional[str] = None
    is_indivisible_block: bool = False
    bounded_worst_case_passes: Optional[bool] = None
    bounded_uncertainty_summary: Optional[dict[str, Any]] = None
    future_limit_release: Optional[AdLimit] = None
    delivery_ids: list[str] = Field(default_factory=list)
    outcome_report_ids: list[str] = Field(default_factory=list)
    secondary_report_ids: list[str] = Field(default_factory=list)
    pending_settles_on: list[date] = Field(default_factory=list)
    unit_value_usd: Optional[Decimal] = None
    incentive_cost_usd: Optional[Decimal] = None
    net_contribution_usd: Optional[Decimal] = None
    net_value_per_dollar: Optional[Decimal] = None
    yield_per_dollar: Optional[Decimal] = None


# --- Intent & Solver Models ---


class QuestionIntent(BaseModel):
    """Structured semantic interpretation extracted by the LLM from question + brief."""

    requires_media_inspection: bool = False
    media_ad_ids: list[str] = Field(default_factory=list)
    requested_video_window: Optional[str] = None
    requires_ab_comparison: bool = False
    requires_future_test_proposal: bool = False
    requires_new_creative_brief: bool = False
    requires_peer_benchmark: bool = False
    requires_counterfactual_or_stress_test: bool = False
    requires_forecast: bool = False
    mutually_exclusive_full_budget_reservations: bool = False
    floor_projected_outcomes: bool = False
    per_ad_unit_value_usd: dict[str, float] = Field(default_factory=dict)
    per_ad_incentive_cost_usd: dict[str, float] = Field(default_factory=dict)
    explicit_excluded_ad_ids: list[str] = Field(default_factory=list)
    explicit_excluded_scope_ids: list[str] = Field(default_factory=list)
    explicit_candidate_caps_usd: dict[str, float] = Field(default_factory=dict)  # "ad_id|scope_id" -> cap
    future_test_arm_costs_usd: list[float] = Field(default_factory=list)
    future_test_one_time_fees_usd: float = 0.0
    future_test_delivery_days: Optional[int] = None
    future_test_reporting_lag_days: Optional[int] = None
    notes: str = ""


class SolverOutput(BaseModel):
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: Decimal
    objective_value: Decimal
    binding_constraints: list[str] = Field(default_factory=list)
    headroom_notes: list[str] = Field(default_factory=list)
    solver_status: str = "optimal"


# --- Published CSV Output Models ---


def _json_safe_number(val: Optional[Decimal | float | int], decimals: int = 2) -> Optional[int | float]:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    d = Decimal(str(val))
    if not d.is_finite():
        raise ValueError(f"Non-finite number encountered: {val}")
    q = d.quantize(Decimal("1." + "0" * decimals), rounding=ROUND_HALF_UP) if decimals > 0 else d
    if q == q.to_integral_value():
        return int(q)
    return float(q)


def format_decimal_csv(val: Decimal) -> str:
    if not val.is_finite():
        raise ValueError(f"Non-finite decimal: {val}")
    q = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if q == q.to_integral_value():
        return str(int(q))
    return format(q.normalize(), "f")


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: int | float

    @field_validator("allocation_usd")
    @classmethod
    def check_finite_positive(cls, v: int | float) -> int | float:
        if not math.isfinite(float(v)) or float(v) < 0:
            raise ValueError(f"Invalid allocation_usd: {v}")
        return v


class PrimaryMetricOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[int | float] = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetricOut(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    value: Optional[int | float] = None
    unit: str
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: int | float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetricEntry(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetricOut
    secondary: SecondaryMetricOut
    spend_usd: Optional[int | float] = None
    qualifying_outcomes: Optional[int] = None


class CreativeRecommendationEntry(BaseModel):
    model_config = ConfigDict(extra="allow")
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonEntry(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[int | float] = None
    available_for_test_usd: Optional[int | float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRefEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CampaignPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: Decimal
    decision_metrics_json: list[DecisionMetricEntry] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationEntry] = Field(default_factory=list)
    comparisons_json: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefEntry] = Field(default_factory=list)
    rationale: str

    def to_csv_dict(self) -> dict[str, str]:
        def dump_compact(items: list[BaseModel]) -> str:
            payload = [it.model_dump(exclude_none=False) for it in items]
            # Strip optional None fields cleanly while keeping required nulls (value, meets_limit, comparison_id, ad_variant_id)
            cleaned = []
            for obj in payload:
                cleaned.append(_clean_output_obj(obj))
            text = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            return text

        return {
            "case_id": self.case_id,
            "allocations_json": dump_compact(self.allocations_json),
            "unallocated_budget_usd": format_decimal_csv(self.unallocated_budget_usd),
            "decision_metrics_json": dump_compact(self.decision_metrics_json),
            "creative_recommendations_json": dump_compact(self.creative_recommendations_json),
            "comparisons_json": dump_compact(self.comparisons_json),
            "evidence_refs_json": dump_compact(self.evidence_refs_json),
            "rationale": " ".join(self.rationale.split()),
        }


_KEEP_NULL_KEYS = {
    "value",
    "meets_limit",
    "comparison_id",
    "ad_variant_id",
}


def _clean_output_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if v is None and k not in _KEEP_NULL_KEYS:
                continue
            out[k] = _clean_output_obj(v)
        return out
    if isinstance(obj, list):
        return [_clean_output_obj(x) for x in obj]
    return obj
