"""Deterministic metric engine, snapshot status classification, pooling, and stress tests."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Optional

from models import (
    AdCreative,
    AdLimit,
    CandidateEvaluation,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    OutcomeReport,
    PrimaryMetricCalc,
    QuestionIntent,
    SecondaryMetricCalc,
    SecondaryOperator,
    SecondaryReport,
)


def evaluate_secondary_operator(
    value: Optional[Decimal],
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> Optional[bool]:
    """Compare unrounded rate against inclusive operator boundary (<= or >=)."""
    if value is None:
        return None
    if operator == SecondaryOperator.LTE:
        return value <= limit_pct
    if operator == SecondaryOperator.GTE:
        return value >= limit_pct
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_rate_pct(numerator: Optional[int], denominator: Optional[int]) -> Optional[Decimal]:
    """Return 100 * n / d as exact Decimal; 0 if n==0 and d>0; None if d==0 or missing."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    if numerator == 0:
        return Decimal("0")
    return (Decimal(numerator) * Decimal("100")) / Decimal(denominator)


def compute_cpa(spend_usd: Decimal, outcomes: Optional[int]) -> Optional[Decimal]:
    """Return spend / outcomes if outcomes > 0; None when outcomes == 0 or missing."""
    if outcomes is None or outcomes <= 0 or spend_usd < 0:
        return None
    return spend_usd / Decimal(outcomes)


def compute_outcomes_per_100(spend_usd: Decimal, outcomes: Optional[int]) -> Optional[Decimal]:
    if outcomes is None or spend_usd <= 0:
        return None
    return (Decimal(outcomes) * Decimal("100")) / spend_usd


def compute_net_value_metrics(
    spend_usd: Decimal,
    outcomes: Optional[int],
    unit_value_usd: Optional[Decimal],
    incentive_cost_usd: Optional[Decimal],
) -> tuple[Optional[Decimal], Optional[Decimal]]:
    """Compute (net_contribution_usd, net_value_per_dollar) from settled counts and unit economics."""
    if outcomes is None or unit_value_usd is None:
        return None, None
    inc = incentive_cost_usd if incentive_cost_usd is not None else Decimal("0")
    net_contrib = Decimal(outcomes) * (unit_value_usd - inc) - spend_usd
    nv_per_dollar = (net_contrib / spend_usd) if spend_usd > 0 else None
    return net_contrib, nv_per_dollar


def classify_outcome_status(report: Optional[OutcomeReport], as_of: date) -> MetricStatus:
    if report is None:
        return MetricStatus.UNAVAILABLE
    mdef = (report.measurement_definition or "").lower()
    if report.count is None:
        if report.settles_on is not None or "pending" in mdef or "open" in mdef:
            return MetricStatus.PENDING
        return MetricStatus.UNAVAILABLE
    if any(tok in mdef for tok in ("partial export", "partial", "incomplete", "only the first")):
        return MetricStatus.PARTIAL_WINDOW
    if "pending" in mdef or "provisional" in mdef:
        return MetricStatus.PENDING
    if report.settles_on is not None and report.settles_on > as_of:
        return MetricStatus.PENDING
    return MetricStatus.CONFIRMED


def classify_secondary_status(report: Optional[SecondaryReport], as_of: date) -> MetricStatus:
    if report is None:
        return MetricStatus.UNAVAILABLE
    if report.numerator is None or report.denominator is None:
        if report.settles_on is not None:
            return MetricStatus.PENDING
        return MetricStatus.UNAVAILABLE
    if report.denominator <= 0:
        return MetricStatus.UNAVAILABLE
    if report.settles_on is not None and report.settles_on > as_of:
        return MetricStatus.PENDING
    return MetricStatus.CONFIRMED


def combine_statuses(statuses: list[MetricStatus]) -> MetricStatus:
    if not statuses:
        return MetricStatus.UNAVAILABLE
    if any(s == MetricStatus.PENDING for s in statuses):
        return MetricStatus.PENDING
    if any(s == MetricStatus.UNAVAILABLE for s in statuses):
        return MetricStatus.UNAVAILABLE
    if any(s == MetricStatus.PARTIAL_WINDOW for s in statuses):
        return MetricStatus.PARTIAL_WINDOW
    if any(s == MetricStatus.PROJECTED for s in statuses):
        return MetricStatus.PROJECTED
    return MetricStatus.CONFIRMED


def build_candidate_evaluations(
    request: MarketingRequest,
    scopes: list[CaseScope],
    ads_by_id: dict[str, AdCreative],
    deliveries: list[DeliveryRecord],
    outcome_reports: list[OutcomeReport],
    secondary_reports: list[SecondaryReport],
    active_limits: dict[tuple[str, str], AdLimit],
    future_limits: dict[tuple[str, str], list[AdLimit]],
    intent: Optional[QuestionIntent] = None,
    media_observations: Optional[dict[str, Any]] = None,
) -> list[CandidateEvaluation]:
    """Deterministically evaluate every (ad_id, scope_id) pair present in deliveries or active limits."""
    scope_map = {s.scope_id: s for s in scopes}
    outcome_by_deliv = {(r.delivery_id, r.event): r for r in outcome_reports}
    secondary_by_deliv = {(r.delivery_id, r.metric): r for r in secondary_reports}

    # Group deliveries by (ad_id, scope_id)
    delivs_by_pair: dict[tuple[str, str], list[DeliveryRecord]] = {}
    for d in deliveries:
        delivs_by_pair.setdefault((d.ad_id, d.scope_id), []).append(d)

    # Also consider (ad_id, scope_id) present in active_limits for campaign ads even if no prior delivery
    all_pairs = set(delivs_by_pair.keys())
    for (sid, aid) in active_limits.keys():
        if sid in scope_map and aid in ads_by_id:
            all_pairs.add((aid, sid))

    evaluations: list[CandidateEvaluation] = []
    for ad_id, scope_id in sorted(all_pairs, key=lambda x: (x[1], x[0])):
        scope = scope_map.get(scope_id)
        ad = ads_by_id.get(ad_id)
        if scope is None or ad is None:
            continue

        pair_deliveries = delivs_by_pair.get((ad_id, scope_id), [])
        spend = sum((d.spend_usd for d in pair_deliveries), Decimal("0"))
        d_ids = [d.delivery_id for d in pair_deliveries]

        # Outcome aggregation across deliveries for this (ad, scope)
        out_statuses: list[MetricStatus] = []
        out_ids: list[str] = []
        out_total: Optional[int] = 0 if pair_deliveries else None
        pending_dates: list[date] = []

        for d in pair_deliveries:
            rep = outcome_by_deliv.get((d.delivery_id, request.success_event))
            st = classify_outcome_status(rep, request.as_of)
            out_statuses.append(st)
            if rep is not None:
                out_ids.append(rep.report_id)
                if rep.settles_on is not None:
                    pending_dates.append(rep.settles_on)
            if st == MetricStatus.CONFIRMED and rep is not None and rep.count is not None:
                if out_total is not None:
                    out_total += rep.count
            else:
                out_total = None

        agg_outcome_status = combine_statuses(out_statuses) if pair_deliveries else MetricStatus.UNAVAILABLE

        # Secondary aggregation across deliveries for this (ad, scope)
        sec_statuses: list[MetricStatus] = []
        sec_ids: list[str] = []
        sec_num: Optional[int] = 0 if pair_deliveries else None
        sec_den: Optional[int] = 0 if pair_deliveries else None

        for d in pair_deliveries:
            srep = secondary_by_deliv.get((d.delivery_id, request.secondary_metric))
            sst = classify_secondary_status(srep, request.as_of)
            sec_statuses.append(sst)
            if srep is not None:
                sec_ids.append(srep.report_id)
                if srep.settles_on is not None:
                    pending_dates.append(srep.settles_on)
            if sst == MetricStatus.CONFIRMED and srep is not None and srep.numerator is not None and srep.denominator is not None:
                if sec_num is not None and sec_den is not None:
                    sec_num += srep.numerator
                    sec_den += srep.denominator
            else:
                sec_num = None
                sec_den = None

        agg_sec_status = combine_statuses(sec_statuses) if pair_deliveries else MetricStatus.UNAVAILABLE
        sec_rate = compute_rate_pct(sec_num, sec_den) if agg_sec_status == MetricStatus.CONFIRMED else None
        meets_limit = (
            evaluate_secondary_operator(sec_rate, request.secondary_operator, request.secondary_limit_pct)
            if agg_sec_status == MetricStatus.CONFIRMED
            else None
        )

        sec_calc = SecondaryMetricCalc(
            name=request.secondary_metric,
            value=sec_rate,
            unit="percent",
            status=agg_sec_status,
            operator=request.secondary_operator,
            limit=request.secondary_limit_pct,
            meets_limit=meets_limit,
            numerator=sec_num,
            denominator=sec_den,
        )

        # Limits & caps (resolve active signed terms before net_value / eligibility checks)
        lim = active_limits.get((scope_id, ad_id))
        future_lims = future_limits.get((scope_id, ad_id), [])
        next_future = sorted(future_lims, key=lambda x: x.effective_on)[0] if future_lims else None
        is_indiv_block, lim_unit_val = parse_signed_limit_terms(lim)

        # Resolve unit economics for net_value
        q_signed_contribs = (
            extract_question_signed_contributions(request.question, request.as_of, set(ads_by_id.keys()))
            if request.objective == ObjectiveType.NET_VALUE
            else {}
        )
        unit_val = request.outcome_value_usd
        inc_cost = request.incentive_cost_usd
        if lim_unit_val is not None and unit_val is None:
            unit_val = lim_unit_val
        if ad_id in q_signed_contribs and unit_val is None:
            unit_val = q_signed_contribs[ad_id]
        if intent is not None:
            if ad_id in intent.per_ad_unit_value_usd and lim_unit_val is None:
                unit_val = Decimal(str(intent.per_ad_unit_value_usd[ad_id]))
            if ad_id in intent.per_ad_incentive_cost_usd and inc_cost is None:
                inc_cost = Decimal(str(intent.per_ad_incentive_cost_usd[ad_id]))

        net_contrib, nv_per_dollar = compute_net_value_metrics(spend, out_total, unit_val, inc_cost)
        yield_per_dollar = (
            (Decimal(out_total) / spend) if (out_total is not None and spend > 0) else None
        )

        # Primary metric calculation
        if request.objective == ObjectiveType.COST_PER_OUTCOME:
            cpa = compute_cpa(spend, out_total) if agg_outcome_status == MetricStatus.CONFIRMED else None
            prim_status = agg_outcome_status
            if agg_outcome_status == MetricStatus.CONFIRMED and cpa is None:
                # 0 confirmed outcomes -> CPA undefined/unavailable
                prim_status = MetricStatus.UNAVAILABLE
            prim_calc = PrimaryMetricCalc(
                name="cost_per_outcome",
                value=cpa,
                unit="USD",
                status=prim_status,
                raw_spend_usd=spend,
                raw_qualifying_outcomes=out_total,
            )
        elif request.objective == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
            # Historical confirmed count as primary evidence (note: forecasts are separate)
            prim_calc = PrimaryMetricCalc(
                name="confirmed_outcomes",
                value=Decimal(out_total) if (agg_outcome_status == MetricStatus.CONFIRMED and out_total is not None) else None,
                unit="outcomes",
                status=agg_outcome_status,
                raw_spend_usd=spend,
                raw_qualifying_outcomes=out_total,
            )
        elif request.objective == ObjectiveType.NET_VALUE:
            prim_status = agg_outcome_status
            if agg_outcome_status == MetricStatus.CONFIRMED and net_contrib is None:
                prim_status = MetricStatus.UNAVAILABLE
            prim_calc = PrimaryMetricCalc(
                name="net_value",
                value=net_contrib,
                unit="USD",
                status=prim_status,
                raw_spend_usd=spend,
                raw_qualifying_outcomes=out_total,
            )
        else:
            raise ValueError(f"Unsupported objective: {request.objective}")

        scope_cap = scope.max_spend_usd
        ad_cap = lim.max_spend_usd if lim is not None else None
        ad_rem_cap = lim.remaining_capacity if lim is not None else None

        # Effective candidate cap from scope, ad limit, remaining capacity, and explicit request cap
        cap_candidates: list[Decimal] = [request.budget_usd]
        if scope_cap is not None:
            cap_candidates.append(scope_cap)
        if ad_cap is not None:
            cap_candidates.append(ad_cap)
        if ad_rem_cap is not None:
            if ad_rem_cap <= 0:
                cap_candidates.append(Decimal("0"))
            elif yield_per_dollar is not None and yield_per_dollar > 0:
                cap_candidates.append(Decimal(ad_rem_cap) / yield_per_dollar)
        if intent is not None:
            pair_key = f"{ad_id}|{scope_id}"
            if pair_key in intent.explicit_candidate_caps_usd:
                cap_candidates.append(Decimal(str(intent.explicit_candidate_caps_usd[pair_key])))
        effective_cap = min(cap_candidates) if cap_candidates else request.budget_usd

        # Eligibility checks (including copy language & explicit bounded uncertainty / visual address locks)
        reasons: list[str] = []
        if ad.ad_source != "campaign" or ad.campaign_id != request.campaign_id:
            reasons.append(f"Non-client or wrong-campaign ad (source={ad.ad_source}, campaign={ad.campaign_id}).")
        if scope.eligible is not True:
            reasons.append(f"Scope {scope_id} is not eligible (eligible={scope.eligible}).")
        if scope.eligible is True and not check_copy_language_match(ad.ad_copy, scope.language):
            reasons.append(f"Ad copy language does not match required scope language ({scope.language}).")
        if scope.eligible is True and media_observations is not None:
            vis_err = check_visual_location_compliance(request, scope, ad_id, active_limits, media_observations)
            if vis_err:
                reasons.append(vis_err)
        if scope_cap is not None and scope_cap <= 0:
            reasons.append(f"Scope {scope_id} has zero spend cap ({scope_cap}).")
        if ad_cap is not None and ad_cap <= 0:
            reasons.append(f"Ad limit {lim.limit_id} caps spend at $0 ({lim.reason}).")
        if ad_rem_cap is not None and ad_rem_cap <= 0:
            reasons.append(f"Ad limit {lim.limit_id} has zero remaining capacity.")
        if intent is not None:
            if ad_id in intent.explicit_excluded_ad_ids:
                reasons.append(f"Ad {ad_id} excluded by explicit request condition.")
            if scope_id in intent.explicit_excluded_scope_ids:
                reasons.append(f"Scope {scope_id} excluded by explicit request condition.")
            if f"{ad_id}|{scope_id}" in intent.explicit_candidate_caps_usd and intent.explicit_candidate_caps_usd[f"{ad_id}|{scope_id}"] <= 0:
                reasons.append("Excluded by explicit zero request cap.")
        if not pair_deliveries:
            reasons.append("No historical delivery evidence in this scope by cutoff.")
        elif agg_outcome_status != MetricStatus.CONFIRMED:
            reasons.append(f"Qualifying outcome status is {agg_outcome_status.value}, not confirmed.")
        elif out_total is None or out_total <= 0:
            reasons.append("Zero or missing qualifying outcomes in settled evidence.")

        bounded_wc_passes: Optional[bool] = None
        bounded_summary: Optional[dict[str, Any]] = None
        if agg_sec_status != MetricStatus.CONFIRMED:
            bu_spec = extract_bounded_uncertainty_spec(
                request.question, request.secondary_operator, request.secondary_limit_pct
            )
            # Match pending secondary delivery whose fixed denominator equals the authorized cohort denominator
            pending_match = any(
                srep.denominator is not None and int(srep.denominator) == bu_spec["fixed_denominator"]
                for d in pair_deliveries
                if (srep := secondary_by_deliv.get((d.delivery_id, request.secondary_metric))) is not None
                and classify_secondary_status(srep, request.as_of) == MetricStatus.PENDING
            ) if bu_spec is not None else False
            if bu_spec is not None and pending_match and agg_sec_status == MetricStatus.PENDING:
                bounded_summary = bu_spec
                bounded_wc_passes = bool(bu_spec["worst_case_passes"])
                if not bounded_wc_passes:
                    reasons.append(
                        f"Worst-case secondary rate {bu_spec['worst_case_rate_pct']:.2f}% "
                        f"({bu_spec['worst_case_num']}/{bu_spec['fixed_denominator']}) fails authorized bound "
                        f"{request.secondary_operator.value} {request.secondary_limit_pct}%."
                    )
            else:
                reasons.append(f"Secondary metric status is {agg_sec_status.value}, not confirmed.")
        elif meets_limit is not True:
            reasons.append(
                f"Secondary metric {sec_rate:.2f}% fails {request.secondary_operator.value} {request.secondary_limit_pct}%."
                if sec_rate is not None
                else "Secondary metric fails limit."
            )
        is_excl_booking = is_indiv_block or (intent is not None and intent.mutually_exclusive_full_budget_reservations)
        if request.objective == ObjectiveType.NET_VALUE:
            if nv_per_dollar is None:
                reasons.append("Net value unit economics unavailable.")
            elif nv_per_dollar <= 0 and not is_excl_booking:
                reasons.append(f"Non-positive net value per ad dollar ({nv_per_dollar:.4f}).")

        is_eligible = len(reasons) == 0 and effective_cap > 0

        evaluations.append(
            CandidateEvaluation(
                ad_variant_id=ad_id,
                scope_id=scope_id,
                ad_source=ad.ad_source,
                scope_eligible=scope.eligible,
                is_eligible_for_funding=is_eligible,
                exclusion_reasons=reasons,
                spend_usd=spend,
                qualifying_outcomes=out_total,
                outcome_status=agg_outcome_status,
                primary=prim_calc,
                secondary=sec_calc,
                scope_max_spend_usd=scope_cap,
                ad_max_spend_usd=ad_cap,
                ad_remaining_capacity=ad_rem_cap,
                effective_cap_usd=effective_cap,
                active_limit_id=lim.limit_id if lim else None,
                ad_limit_reason=lim.reason if lim else None,
                is_indivisible_block=is_indiv_block,
                bounded_worst_case_passes=bounded_wc_passes,
                bounded_uncertainty_summary=bounded_summary,
                future_limit_release=next_future,
                delivery_ids=d_ids,
                outcome_report_ids=out_ids,
                secondary_report_ids=sec_ids,
                pending_settles_on=sorted(set(pending_dates)),
                unit_value_usd=unit_val,
                incentive_cost_usd=inc_cost,
                net_contribution_usd=net_contrib,
                net_value_per_dollar=nv_per_dollar,
                yield_per_dollar=yield_per_dollar,
            )
        )

    return evaluations


# --- Generic Pooling, Counterfactual, Forecast & Test Feasibility Calculators ---


def pool_delivery_metrics(
    deliveries: list[DeliveryRecord],
    outcome_reports: list[OutcomeReport],
    secondary_reports: list[SecondaryReport],
    success_event: str,
    secondary_metric: str,
    operator: SecondaryOperator,
    limit_pct: Decimal,
    as_of: date,
) -> dict[str, object]:
    """Pool compatible deliveries by summing spend, qualifying counts, and guardrail numerators/denominators."""
    out_map = {(r.delivery_id, r.event): r for r in outcome_reports}
    sec_map = {(r.delivery_id, r.metric): r for r in secondary_reports}
    total_spend = sum((d.spend_usd for d in deliveries), Decimal("0"))
    total_q: Optional[int] = 0 if deliveries else None
    out_statuses: list[MetricStatus] = []
    sec_num: Optional[int] = 0 if deliveries else None
    sec_den: Optional[int] = 0 if deliveries else None
    sec_statuses: list[MetricStatus] = []

    for d in deliveries:
        orow = out_map.get((d.delivery_id, success_event))
        ost = classify_outcome_status(orow, as_of)
        out_statuses.append(ost)
        if ost == MetricStatus.CONFIRMED and orow and orow.count is not None:
            if total_q is not None:
                total_q += orow.count
        else:
            total_q = None

        srow = sec_map.get((d.delivery_id, secondary_metric))
        sst = classify_secondary_status(srow, as_of)
        sec_statuses.append(sst)
        if sst == MetricStatus.CONFIRMED and srow and srow.numerator is not None and srow.denominator is not None:
            if sec_num is not None and sec_den is not None:
                sec_num += srow.numerator
                sec_den += srow.denominator
        else:
            sec_num = None
            sec_den = None

    cpa = compute_cpa(total_spend, total_q)
    rate = compute_rate_pct(sec_num, sec_den)
    meets = evaluate_secondary_operator(rate, operator, limit_pct)
    return {
        "delivery_ids": [d.delivery_id for d in deliveries],
        "spend_usd": float(total_spend),
        "qualifying_outcomes": total_q,
        "outcome_status": combine_statuses(out_statuses).value,
        "cpa_usd": float(cpa) if cpa is not None else None,
        "outcomes_per_100_usd": float(compute_outcomes_per_100(total_spend, total_q)) if compute_outcomes_per_100(total_spend, total_q) is not None else None,
        "secondary_numerator": sec_num,
        "secondary_denominator": sec_den,
        "secondary_rate_pct": float(rate) if rate is not None else None,
        "secondary_status": combine_statuses(sec_statuses).value,
        "meets_limit": meets,
    }


def guardrail_slack_pp(rate_pct: Optional[Decimal], operator: SecondaryOperator, limit_pct: Decimal) -> Optional[Decimal]:
    """Positive slack means passing headroom in percentage points; negative means breach magnitude."""
    if rate_pct is None:
        return None
    if operator == SecondaryOperator.LTE:
        return limit_pct - rate_pct
    return rate_pct - limit_pct


def stress_test_one_event(
    numerator: int,
    denominator: int,
    delta_num: int,
    delta_den: int,
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> dict[str, object]:
    """Compute exact guardrail rate and pass/fail after adding/removing an event."""
    new_num = numerator + delta_num
    new_den = denominator + delta_den
    new_rate = compute_rate_pct(new_num, new_den)
    meets = evaluate_secondary_operator(new_rate, operator, limit_pct)
    return {
        "new_numerator": new_num,
        "new_denominator": new_den,
        "new_rate_pct": float(new_rate) if new_rate is not None else None,
        "meets_limit": meets,
    }


def max_tolerable_count(denominator: int, operator: SecondaryOperator, limit_pct: Decimal) -> Optional[int]:
    """For <= L: max integer numerator with n/d*100 <= L. For >= L: min integer numerator with n/d*100 >= L."""
    if denominator <= 0:
        return None
    exact = (Decimal(denominator) * limit_pct) / Decimal("100")
    if operator == SecondaryOperator.LTE:
        return int(exact.to_integral_value(rounding=ROUND_FLOOR))
    return int(math.ceil(exact))


def forecast_outcomes_for_spend(
    proposed_spend_usd: Decimal,
    historical_spend_usd: Decimal,
    historical_outcomes: int,
    floor_whole: bool = False,
) -> Optional[Decimal]:
    if historical_spend_usd <= 0 or proposed_spend_usd < 0:
        return None
    proj = (proposed_spend_usd * Decimal(historical_outcomes)) / historical_spend_usd
    if floor_whole:
        return proj.to_integral_value(rounding=ROUND_FLOOR)
    return proj


def compute_test_feasibility(
    arm_costs_usd: list[Decimal],
    one_time_fees_usd: Decimal,
    available_for_test_usd: Decimal,
    as_of: date,
    decision_deadline: Optional[date] = None,
    delivery_days: Optional[int] = None,
    reporting_lag_days: Optional[int] = None,
) -> dict[str, object]:
    """Compute future A/B test cost & deadline feasibility without deducting from rollout budget."""
    estimated_cost = sum(arm_costs_usd, Decimal("0")) + one_time_fees_usd
    fits_budget = estimated_cost <= available_for_test_usd
    out: dict[str, object] = {
        "estimated_cost_usd": float(estimated_cost.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "available_for_test_usd": float(available_for_test_usd.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "fits_budget": fits_budget,
        "shortfall_usd": float(max(Decimal("0"), estimated_cost - available_for_test_usd).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
    }
    if delivery_days is not None and reporting_lag_days is not None:
        total_days = delivery_days + reporting_lag_days
        settle_date = as_of + timedelta(days=total_days)
        out["total_days_to_settle"] = total_days
        out["expected_settle_date"] = settle_date.isoformat()
        if decision_deadline is not None:
            out["fits_deadline"] = settle_date <= decision_deadline
    return out


_NUM_WORDS = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _parse_int_or_word(token: str) -> Optional[int]:
    t = token.strip().lower()
    if t.isdigit():
        return int(t)
    return _NUM_WORDS.get(t)


def parse_signed_limit_terms(lim: Optional[AdLimit]) -> tuple[bool, Optional[Decimal]]:
    """Return (is_indivisible_block, signed_unit_contribution_usd) from an active AdLimit."""
    if lim is None or not lim.reason:
        return False, None
    rl = lim.reason.lower()
    if any(tok in rl for tok in ("provisional", "unsigned", "next-cycle", "not approved", "supersedes it")):
        return False, None
    is_indiv = any(tok in rl for tok in ("signed indivisible booking", "no partial placement", "full block price"))
    contrib: Optional[Decimal] = None
    if "signed" in rl:
        m = re.search(r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying", rl)
        if m:
            contrib = Decimal(m.group(1))
    return is_indiv, contrib


def extract_question_signed_contributions(
    question: str,
    as_of: date,
    valid_ad_ids: set[str],
) -> dict[str, Decimal]:
    """Extract effective signed per-ad contribution amounts explicitly stated in request question."""
    ql = question.lower()
    m_date = re.search(r"(?:published\s+and\s+)?effective\s+on\s+(\d{4}-\d{2}-\d{2})", ql)
    if m_date:
        try:
            if date.fromisoformat(m_date.group(1)) > as_of:
                return {}
        except ValueError:
            pass
    out: dict[str, Decimal] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)\b", ql):
        aid = m.group(2)
        if aid in valid_ad_ids:
            out[aid] = Decimal(m.group(1))
    return out


def extract_question_test_pricing(question: str) -> dict[str, Any]:
    """Deterministically extract two-arm experiment media cost + setup fees from question text."""
    ql = question.lower()
    arm_costs: list[float] = []
    # Pattern 1: "$X of media per arm" / "$X per arm" / "$X for each arm"
    m_per = re.search(
        r"\$(\d+(?:\.\d+)?)\s+(?:of\s+media\s+)?(?:per|for\s+each)\s+arm\b",
        ql,
    )
    if m_per:
        v = float(m_per.group(1))
        arm_costs = [v, v]
    else:
        # Pattern 2: "at $X per arm" or "control $X ... treatment $Y"
        m_two = re.search(
            r"(?:control|arm\s*a)[^$\n]{0,30}\$(\d+(?:\.\d+)?).*?(?:treatment|arm\s*b)[^$\n]{0,30}\$(\d+(?:\.\d+)?)",
            ql,
        )
        if m_two:
            arm_costs = [float(m_two.group(1)), float(m_two.group(2))]

    fee = 0.0
    m_fee = re.search(
        r"(?:one-time\s+\$(\d+(?:\.\d+)?)|\$(\d+(?:\.\d+)?)\s+(?:one-time\s+)?(?:setup|creative|production)\s+fee)",
        ql,
    )
    if m_fee:
        fee_str = m_fee.group(1) or m_fee.group(2)
        if fee_str:
            fee = float(fee_str)
    return {"arm_costs_usd": arm_costs, "one_time_fees_usd": fee}


def extract_bounded_uncertainty_spec(
    question: str,
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> Optional[dict[str, Any]]:
    """Parse explicitly authorized fixed-cohort worst-case guardrail bounds when stated in request."""
    ql = question.lower()
    if not (("worst-case" in ql or "worst case" in ql) and "adjudicated" in ql and "unresolved" in ql):
        return None
    if not ("denominator stays" in ql or "at most one" in ql or "fixed" in ql):
        return None
    m_den = re.search(r"(?:fixed\s+(\d+)[-\s]|denominator\s+stays\s+(\d+))", ql)
    m_adj = re.search(r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+have\s+been\s+adjudicated", ql)
    m_unr = re.search(r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:are|is)\s+unresolved", ql)
    m_ev = re.search(
        r"records?\s+(\d+|zero|no|one|two|three|four|five|six|seven|eight|nine|ten)\s+[a-z_\-\s]*among\s+the\s+\d+\s+adjudicated",
        ql,
    )
    if not (m_den and m_adj and m_unr and m_ev):
        return None
    fixed_den = int(m_den.group(1) or m_den.group(2))
    adj_cnt = _parse_int_or_word(m_adj.group(1))
    unr_cnt = _parse_int_or_word(m_unr.group(1))
    adj_ev = _parse_int_or_word(m_ev.group(1))
    if fixed_den <= 0 or adj_cnt is None or unr_cnt is None or adj_ev is None:
        return None
    best_num = adj_ev
    worst_num = adj_ev + unr_cnt
    best_rate = (Decimal(best_num) * Decimal("100")) / Decimal(fixed_den)
    worst_rate = (Decimal(worst_num) * Decimal("100")) / Decimal(fixed_den)
    wc_passes = bool(evaluate_secondary_operator(worst_rate, operator, limit_pct))
    max_tol = max_tolerable_count(fixed_den, operator, limit_pct)
    add_tol = max(0, max_tol - adj_ev) if (max_tol is not None and operator == SecondaryOperator.LTE) else None
    return {
        "fixed_denominator": fixed_den,
        "adjudicated_count": adj_cnt,
        "unresolved_count": unr_cnt,
        "adjudicated_events": adj_ev,
        "best_case_num": best_num,
        "worst_case_num": worst_num,
        "best_case_rate_pct": float(best_rate.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "worst_case_rate_pct": float(worst_rate.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
        "max_tolerable_total": max_tol,
        "additional_tolerable_events": add_tol,
        "worst_case_passes": wc_passes,
    }


def check_copy_language_match(ad_copy: Optional[str], scope_language: Optional[str]) -> bool:
    """Verify ad copy matches explicit non-English target scope language."""
    if not scope_language or not ad_copy:
        return True
    lang = scope_language.strip().lower().split("-", 1)[0]
    if lang == "en":
        return True
    if lang in ("mr", "hi"):
        return bool(re.search(r"[\u0900-\u097F]", ad_copy))
    if lang == "te":
        return bool(re.search(r"[\u0C00-\u0C7F]", ad_copy))
    if lang == "ko":
        return bool(re.search(r"[\uAC00-\uD7AF]", ad_copy))
    if lang == "es":
        if re.search(r"[áéíóúñü¿¡]", ad_copy.lower()):
            return True
        words = set(re.findall(r"[a-z]+", ad_copy.lower()))
        es_hits = len(words & {"el", "la", "los", "las", "un", "una", "tu", "tus", "para", "con", "por", "en", "de", "del", "prueba", "comparte", "primer", "pago", "modo", "enlace"})
        return es_hits >= 2
    if lang == "fr":
        if re.search(r"[àâäéèêëîïôùûüÿç]", ad_copy.lower()):
            return True
        words = set(re.findall(r"[a-z]+", ad_copy.lower()))
        return len(words & {"le", "la", "les", "pour", "avec", "votre", "vos", "dans", "sur", "essai"}) >= 2
    return True


def check_visual_location_compliance(
    request: MarketingRequest,
    scope: CaseScope,
    ad_id: str,
    active_limits: dict[tuple[str, str], AdLimit],
    media_observations: dict[str, Any],
) -> Optional[str]:
    """Detect explicit uncropped full-image location conflicts (e.g., locked asset showing another store city)."""
    ql = request.question.lower()
    if "displays no other store address" not in ql and "shows the correct location" not in ql:
        return None
    if not ("must run in full" in ql or "no alternate artwork, crop" in ql):
        return None
    lim = active_limits.get((scope.scope_id, ad_id))
    if lim and lim.reason and any(tok in lim.reason.lower() for tok in ("crop", "cleared render", "top 76%")):
        return None
    obs_entry = media_observations.get(ad_id) or {}
    vobs = obs_entry.get("visual_observation") if isinstance(obs_entry, dict) else None
    if not isinstance(vobs, dict):
        return None
    text_parts: list[str] = []
    for scene in vobs.get("visible_scenes") or []:
        if isinstance(scene, dict):
            ost = scene.get("on_screen_text") or []
            if isinstance(ost, list):
                text_parts.extend(str(x) for x in ost)
            elif isinstance(ost, str):
                text_parts.append(ost)
    joined = " ".join(text_parts).lower()
    if not joined:
        return None
    target_region = (scope.region or "").strip().lower()
    # Look for explicit street/pin address lines naming a different city while target region is absent
    has_pin_addr = bool(re.search(r"\b\d{6}\b", joined) or any(tok in joined for tok in ("plot no", "road", "nagar", "maharashtra")))
    if has_pin_addr and target_region and target_region not in joined:
        return f"Visual asset displays another store address while production is locked without crop for {scope.region}."
    return None
