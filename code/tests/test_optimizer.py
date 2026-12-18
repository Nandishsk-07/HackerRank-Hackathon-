"""Optimization and property-based tests for feasibility-first budget solver (Gate 4)."""

from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from models import (
    AdCreative,
    AdLimit,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    ObjectiveType,
    OutcomeReport,
    QuestionIntent,
    SecondaryOperator,
    SecondaryReport,
)
from tools.metrics import build_candidate_evaluations
from tools.optimizer import solve_budget


def _make_req(objective: ObjectiveType = ObjectiveType.COST_PER_OUTCOME, budget: str = "200") -> MarketingRequest:
    return MarketingRequest(
        case_id="case_test",
        campaign_id="camp_1",
        question="Allocate budget",
        as_of=date(2026, 6, 5),
        decision_deadline=date(2026, 6, 10),
        budget_usd=Decimal(budget),
        objective=objective,
        success_event="order",
        outcome_value_usd=Decimal("30") if objective == ObjectiveType.NET_VALUE else None,
        incentive_cost_usd=Decimal("5") if objective == ObjectiveType.NET_VALUE else None,
        secondary_metric="fail_rate",
        secondary_operator=SecondaryOperator.LTE,
        secondary_limit_pct=Decimal("10"),
    )


def test_shared_scope_cap_and_exclusions() -> None:
    req = _make_req(budget="200")
    scopes = [
        CaseScope(scope_id="sc_elig", case_id="case_test", country="US", audience="a", platform="FB", channel="feed", eligible=True, max_spend_usd=Decimal("100")),
        CaseScope(scope_id="sc_inelig", case_id="case_test", country="US", audience="b", platform="FB", channel="feed", eligible=False, max_spend_usd=Decimal("100")),
        CaseScope(scope_id="sc_zero", case_id="case_test", country="US", audience="c", platform="FB", channel="feed", eligible=True, max_spend_usd=Decimal("0")),
    ]
    ads = {
        "ad_win": AdCreative(ad_id="ad_win", campaign_id="camp_1", ad_source="campaign", brand="B"),
        "ad_2nd": AdCreative(ad_id="ad_2nd", campaign_id="camp_1", ad_source="campaign", brand="B"),
        "ad_fail": AdCreative(ad_id="ad_fail", campaign_id="camp_1", ad_source="campaign", brand="B"),
        "ad_pend": AdCreative(ad_id="ad_pend", campaign_id="camp_1", ad_source="campaign", brand="B"),
        "ad_peer": AdCreative(ad_id="ad_peer", campaign_id="camp_1", ad_source="peer", brand="P"),
    }
    delivs = [
        # Eligible shared scope: ad_win ($5 CPA, ad limit $60), ad_2nd ($10 CPA, no ad limit)
        DeliveryRecord(delivery_id="d1", scope_id="sc_elig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("50"), ad_id="ad_win"),
        DeliveryRecord(delivery_id="d2", scope_id="sc_elig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("50"), ad_id="ad_2nd"),
        # Failing guardrail ($2 CPA but 15% fail > 10%)
        DeliveryRecord(delivery_id="d3", scope_id="sc_elig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("20"), ad_id="ad_fail"),
        # Pending guardrail
        DeliveryRecord(delivery_id="d4", scope_id="sc_elig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("20"), ad_id="ad_pend"),
        # Ineligible scope high performer
        DeliveryRecord(delivery_id="d5", scope_id="sc_inelig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("10"), ad_id="ad_win"),
        # Zero cap scope
        DeliveryRecord(delivery_id="d6", scope_id="sc_zero", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("10"), ad_id="ad_win"),
        # Peer ad in eligible scope (must never be funded)
        DeliveryRecord(delivery_id="d7", scope_id="sc_elig", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("10"), ad_id="ad_peer"),
    ]
    outcomes = [
        OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=5, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o3", delivery_id="d3", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o4", delivery_id="d4", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o5", delivery_id="d5", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o6", delivery_id="d6", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o7", delivery_id="d7", event="order", stage="outcome", count=10, reported_on=date(2026, 6, 3)),
    ]
    secs = [
        SecondaryReport(report_id="s1", delivery_id="d1", metric="fail_rate", numerator=1, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),
        SecondaryReport(report_id="s2", delivery_id="d2", metric="fail_rate", numerator=2, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),  # exactly 10% -> passes <=10%
        SecondaryReport(report_id="s3", delivery_id="d3", metric="fail_rate", numerator=3, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),  # 15% -> fails
        SecondaryReport(report_id="s4", delivery_id="d4", metric="fail_rate", numerator=None, denominator=20, window_days=3, reported_on=date(2026, 6, 3), settles_on=date(2026, 6, 8)),
        SecondaryReport(report_id="s5", delivery_id="d5", metric="fail_rate", numerator=0, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),
        SecondaryReport(report_id="s6", delivery_id="d6", metric="fail_rate", numerator=0, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),
        SecondaryReport(report_id="s7", delivery_id="d7", metric="fail_rate", numerator=0, denominator=20, window_days=3, reported_on=date(2026, 6, 3)),
    ]
    limits = {
        ("sc_elig", "ad_win"): AdLimit(
            limit_id="l1", scope_id="sc_elig", ad_id="ad_win", max_spend_usd=Decimal("60"), remaining_capacity=None, effective_on=date(2026, 6, 5), reported_on=date(2026, 6, 5), reason="cap"
        )
    }

    cands = build_candidate_evaluations(req, scopes, ads, delivs, outcomes, secs, limits, {})
    sol = solve_budget(req, cands)
    alloc_map = {a["ad_variant_id"]: a["allocation_usd"] for a in sol.allocations}
    # Shared cap $100: ad_win takes $60 (ad cap), ad_2nd takes remaining $40; total $100, unallocated $100
    assert alloc_map == {"ad_win": 60, "ad_2nd": 40}
    assert sol.unallocated_budget_usd == Decimal("100")


def test_net_value_negative_return_and_exclusive_reservations() -> None:
    req = _make_req(objective=ObjectiveType.NET_VALUE, budget="100")
    scopes = [CaseScope(scope_id="sc1", case_id="case_test", country="US", audience="a", platform="FB", channel="feed", eligible=True, max_spend_usd=Decimal("100"))]
    ads = {
        "ad_neg": AdCreative(ad_id="ad_neg", campaign_id="camp_1", ad_source="campaign", brand="B"),
        "ad_pos": AdCreative(ad_id="ad_pos", campaign_id="camp_1", ad_source="campaign", brand="B"),
    }
    delivs = [
        # ad_neg: $100 spend -> 2 outcomes * ($30 - $5) - $100 = -$50 (negative!)
        DeliveryRecord(delivery_id="d1", scope_id="sc1", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("100"), ad_id="ad_neg"),
        # ad_pos: $100 spend -> 5 outcomes * $25 - $100 = +$25
        DeliveryRecord(delivery_id="d2", scope_id="sc1", delivery_date=date(2026, 6, 1), impressions=100, clicks=10, spend_usd=Decimal("100"), ad_id="ad_pos"),
    ]
    outcomes = [
        OutcomeReport(report_id="o1", delivery_id="d1", event="order", stage="outcome", count=2, reported_on=date(2026, 6, 3)),
        OutcomeReport(report_id="o2", delivery_id="d2", event="order", stage="outcome", count=5, reported_on=date(2026, 6, 3)),
    ]
    secs = [
        SecondaryReport(report_id="s1", delivery_id="d1", metric="fail_rate", numerator=0, denominator=10, window_days=3, reported_on=date(2026, 6, 3)),
        SecondaryReport(report_id="s2", delivery_id="d2", metric="fail_rate", numerator=0, denominator=10, window_days=3, reported_on=date(2026, 6, 3)),
    ]

    cands = build_candidate_evaluations(req, scopes, ads, delivs, outcomes, secs, {}, {})
    sol = solve_budget(req, cands)
    assert sol.allocations == [{"ad_variant_id": "ad_pos", "scope": {"scope_id": "sc1"}, "allocation_usd": 100}]

    # Exclusive reservation with floored outcomes where neither is profitable -> abstain
    req_low = _make_req(objective=ObjectiveType.NET_VALUE, budget="25")
    intent = QuestionIntent(mutually_exclusive_full_budget_reservations=True, floor_projected_outcomes=True)
    # 25 * (5/100) = 1.25 -> floored = 1 -> 1*25 - 25 = $0 (nonpositive!) -> abstain
    cands_low = build_candidate_evaluations(req_low, scopes, ads, delivs, outcomes, secs, {}, {}, intent=intent)
    sol_low = solve_budget(req_low, cands_low, intent=intent)
    assert sol_low.allocations == []
    assert sol_low.unallocated_budget_usd == Decimal("25")
