"""Unit tests for deterministic metric calculations, statuses, operators, and stress tests (Gate 2)."""

from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from models import MetricStatus, OutcomeReport, SecondaryOperator, SecondaryReport
from tools.metrics import (
    classify_outcome_status,
    classify_secondary_status,
    compute_cpa,
    compute_net_value_metrics,
    compute_outcomes_per_100,
    compute_rate_pct,
    compute_test_feasibility,
    evaluate_secondary_operator,
    forecast_outcomes_for_spend,
    guardrail_slack_pp,
    max_tolerable_count,
    stress_test_one_event,
)


def test_zero_vs_null_and_rates() -> None:
    assert compute_rate_pct(0, 25) == Decimal("0")
    assert compute_rate_pct(1, 25) == Decimal("4")
    assert compute_rate_pct(None, 25) is None
    assert compute_rate_pct(0, 0) is None
    assert compute_rate_pct(5, 0) is None

    assert compute_cpa(Decimal("100"), 0) is None
    assert compute_cpa(Decimal("100"), None) is None
    assert compute_cpa(Decimal("72"), 8) == Decimal("9")
    assert compute_outcomes_per_100(Decimal("50"), 10) == Decimal("20")


def test_inclusive_operators_and_unrounded_boundary() -> None:
    # Exact boundary equality passes both <= and >=
    exact_8 = compute_rate_pct(2, 25)  # 8%
    assert exact_8 == Decimal("8")
    assert evaluate_secondary_operator(exact_8, SecondaryOperator.LTE, Decimal("8")) is True
    assert evaluate_secondary_operator(exact_8, SecondaryOperator.GTE, Decimal("8")) is True

    # 8.0001% fails <= 8% even though 2-decimal rounding would display 8.00%
    just_over = Decimal("8.0001")
    assert evaluate_secondary_operator(just_over, SecondaryOperator.LTE, Decimal("8")) is False
    just_under = Decimal("7.9999")
    assert evaluate_secondary_operator(just_under, SecondaryOperator.GTE, Decimal("8")) is False
    assert evaluate_secondary_operator(None, SecondaryOperator.LTE, Decimal("8")) is None


def test_status_classification() -> None:
    as_of = date(2026, 6, 5)
    confirmed = OutcomeReport(
        report_id="r1", delivery_id="d1", event="ev", stage="outcome", count=10, reported_on=date(2026, 6, 3)
    )
    pending = OutcomeReport(
        report_id="r2",
        delivery_id="d1",
        event="ev",
        stage="outcome",
        count=None,
        reported_on=date(2026, 6, 4),
        settles_on=date(2026, 6, 8),
        measurement_definition="Qualification review still open for this cohort.",
    )
    partial = OutcomeReport(
        report_id="r3",
        delivery_id="d1",
        event="ev",
        stage="funnel",
        count=50,
        reported_on=date(2026, 6, 4),
        measurement_definition="Engaged sessions. The final day is a partial export.",
    )
    assert classify_outcome_status(confirmed, as_of) == MetricStatus.CONFIRMED
    assert classify_outcome_status(pending, as_of) == MetricStatus.PENDING
    assert classify_outcome_status(partial, as_of) == MetricStatus.PARTIAL_WINDOW
    assert classify_outcome_status(None, as_of) == MetricStatus.UNAVAILABLE

    sec_zero = SecondaryReport(
        report_id="s1", delivery_id="d1", metric="m", numerator=0, denominator=28, window_days=7, reported_on=date(2026, 6, 5)
    )
    sec_pend = SecondaryReport(
        report_id="s2",
        delivery_id="d1",
        metric="m",
        numerator=None,
        denominator=28,
        window_days=7,
        reported_on=date(2026, 6, 5),
        settles_on=date(2026, 6, 8),
    )
    assert classify_secondary_status(sec_zero, as_of) == MetricStatus.CONFIRMED
    assert classify_secondary_status(sec_pend, as_of) == MetricStatus.PENDING


def test_net_value_and_stress_helpers() -> None:
    contrib, nv_per_d = compute_net_value_metrics(
        spend_usd=Decimal("100"),
        outcomes=10,
        unit_value_usd=Decimal("25"),
        incentive_cost_usd=Decimal("2"),
    )
    # 10 * (25 - 2) - 100 = 130
    assert contrib == Decimal("130")
    assert nv_per_d == Decimal("1.3")

    # Stress test: 2/25 = 8% <= 8%; +1 failure -> 3/25 = 12% fails
    st = stress_test_one_event(2, 25, 1, 0, SecondaryOperator.LTE, Decimal("8"))
    assert st["new_rate_pct"] == 12.0
    assert st["meets_limit"] is False

    assert max_tolerable_count(25, SecondaryOperator.LTE, Decimal("8")) == 2
    assert guardrail_slack_pp(Decimal("5"), SecondaryOperator.LTE, Decimal("8")) == Decimal("3")
    assert forecast_outcomes_for_spend(Decimal("155"), Decimal("75"), 10, floor_whole=True) == Decimal("20")

    feas = compute_test_feasibility(
        arm_costs_usd=[Decimal("40"), Decimal("40")],
        one_time_fees_usd=Decimal("20"),
        available_for_test_usd=Decimal("95"),
        as_of=date(2026, 6, 1),
        decision_deadline=date(2026, 6, 10),
        delivery_days=4,
        reporting_lag_days=3,
    )
    assert feas["estimated_cost_usd"] == 100.0
    assert feas["fits_budget"] is False
    assert feas["fits_deadline"] is True  # June 1 + 7 = June 8 <= June 10
