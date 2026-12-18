"""Independent hard validator checking schema, eligibility, caps, cutoff, and evidence provenance."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Optional

from models import (
    CampaignPlan,
    CandidateEvaluation,
    MarketingRequest,
    MetricStatus,
    SolverOutput,
)
from tools.metrics import evaluate_secondary_operator


def _check_rationale_contradictions(
    rationale: str,
    plan: CampaignPlan,
    test_feasibility: Optional[dict[str, Any]] = None,
) -> list[str]:
    errs: list[str] = []
    rl = rationale.lower()
    total_alloc = sum(Decimal(str(a.allocation_usd)) for a in plan.allocations_json)
    unalloc = Decimal(str(plan.unallocated_budget_usd))

    if total_alloc == 0 and any(tok in rl for tok in ("fully funded", "fully allocated")):
        errs.append("rationale claims plan is fully funded/allocated despite $0 funded allocation.")
    if unalloc > Decimal("0.01") and any(
        tok in rl for tok in ("$0 unallocated", "zero unallocated", "no budget remains", "all budget is exhausted", "leaving $0 remaining", "leaving zero budget")
    ):
        errs.append(f"rationale claims no budget remains despite unallocated_budget_usd={unalloc}.")
    if test_feasibility is not None and "fits_budget" in test_feasibility:
        fits = bool(test_feasibility["fits_budget"])
        if not fits and re.search(r"\b(?:fits|within|supports)\s+(?:the\s+)?(?:remaining\s+|available\s+)?budget\b", rl) and not re.search(
            r"\b(?:does not|doesn't|cannot|can't|not|fails to|exceeds|insufficient|shortfall)\b[^.]{0,40}\b(?:fit|support|budget)\b", rl
        ):
            errs.append(
                f"rationale implies test fits budget despite fits_budget=False (est={test_feasibility.get('estimated_cost_usd')} > avail={test_feasibility.get('available_for_test_usd')})."
            )
    return errs


def validate_plan_hard(
    plan: CampaignPlan,
    request: MarketingRequest,
    candidates: list[CandidateEvaluation],
    solver_output: SolverOutput,
    valid_source_ids: set[str],
    valid_comparisons: dict[str, list[str]],  # comparison_id -> valid arm_ids
    valid_ad_ids: set[str],
    valid_scope_ids: set[str],
    eligible_scope_ids: set[str],
    client_ad_ids: set[str],
    *,
    expected_analyzed_comp_ids: Optional[list[str]] = None,
    requires_proposed_comp: bool = False,
    test_feasibility: Optional[dict[str, Any]] = None,
    require_creative_rec: bool = False,
) -> list[str]:
    """Return a list of hard validation errors; empty list means all hard checks pass."""
    errors: list[str] = []
    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}

    # 1. Allocations & budget reconciliation
    total_alloc = Decimal("0")
    scope_totals: dict[str, Decimal] = {}
    for item in plan.allocations_json:
        aid = item.ad_variant_id
        sid = item.scope.scope_id
        amt = Decimal(str(item.allocation_usd))
        total_alloc += amt
        scope_totals[sid] = scope_totals.get(sid, Decimal("0")) + amt

        if aid not in client_ad_ids:
            errors.append(f"Allocation references non-client or wrong-campaign ad '{aid}'.")
        if sid not in eligible_scope_ids:
            errors.append(f"Allocation references ineligible or unknown scope '{sid}'.")
        cand = cand_map.get((aid, sid))
        if cand is None or not cand.is_eligible_for_funding:
            reasons = "; ".join(cand.exclusion_reasons) if cand else "no candidate record"
            errors.append(f"Allocation funds ineligible candidate ({aid}, {sid}): {reasons}")
        elif cand.effective_cap_usd is not None and amt > cand.effective_cap_usd + Decimal("0.01"):
            errors.append(f"Allocation ({aid}, {sid})=${amt} exceeds effective cap ${cand.effective_cap_usd}.")

    if total_alloc > request.budget_usd + Decimal("0.001"):
        errors.append(f"Total allocation ${total_alloc} exceeds budget ${request.budget_usd}.")

    expected_unalloc = request.budget_usd - total_alloc
    if abs(plan.unallocated_budget_usd - expected_unalloc) > Decimal("0.01"):
        errors.append(
            f"unallocated_budget_usd={plan.unallocated_budget_usd} != budget - allocated ({expected_unalloc})."
        )

    # Shared scope cap check
    for c in candidates:
        if c.scope_max_spend_usd is not None and c.scope_id in scope_totals:
            if scope_totals[c.scope_id] > c.scope_max_spend_usd + Decimal("0.01"):
                errors.append(
                    f"Shared scope cap violated for {c.scope_id}: {scope_totals[c.scope_id]} > {c.scope_max_spend_usd}."
                )

    # Check exact match to solver output
    solver_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]): Decimal(str(a["allocation_usd"])) for a in solver_output.allocations}
    plan_pairs = {(a.ad_variant_id, a.scope.scope_id): Decimal(str(a.allocation_usd)) for a in plan.allocations_json}
    if solver_pairs != plan_pairs:
        errors.append("Plan allocations diverge from verified deterministic solver output.")

    # 2. Decision metrics consistency
    funded_keys = set(plan_pairs.keys())
    reported_keys = {(m.ad_variant_id, m.scope.scope_id) for m in plan.decision_metrics_json}
    for fk in funded_keys:
        if fk not in reported_keys:
            errors.append(f"Funded placement {fk} missing from decision_metrics_json.")

    for dm in plan.decision_metrics_json:
        if dm.ad_variant_id not in valid_ad_ids:
            errors.append(f"decision_metrics references unknown ad_variant_id '{dm.ad_variant_id}'.")
        if dm.scope.scope_id not in valid_scope_ids:
            errors.append(f"decision_metrics references unknown scope_id '{dm.scope.scope_id}'.")
        if dm.secondary.operator != request.secondary_operator.value:
            errors.append(f"decision_metrics secondary operator '{dm.secondary.operator}' != '{request.secondary_operator.value}'.")
        if abs(Decimal(str(dm.secondary.limit)) - request.secondary_limit_pct) > Decimal("0.001"):
            errors.append(f"decision_metrics secondary limit {dm.secondary.limit} != {request.secondary_limit_pct}.")

        if dm.secondary.status != MetricStatus.CONFIRMED.value and dm.secondary.meets_limit is not None:
            errors.append(f"Non-confirmed secondary metric ({dm.ad_variant_id}, {dm.scope.scope_id}) must have meets_limit=null.")
        if dm.secondary.status == MetricStatus.CONFIRMED.value:
            if dm.secondary.value is None or dm.secondary.meets_limit is None:
                errors.append(f"Confirmed secondary metric ({dm.ad_variant_id}, {dm.scope.scope_id}) missing value or meets_limit.")
            else:
                cand = cand_map.get((dm.ad_variant_id, dm.scope.scope_id))
                if cand and cand.secondary.meets_limit is not None and dm.secondary.meets_limit != cand.secondary.meets_limit:
                    errors.append(
                        f"Secondary meets_limit mismatch for ({dm.ad_variant_id}, {dm.scope.scope_id}): "
                        f"got {dm.secondary.meets_limit}, exact unrounded check is {cand.secondary.meets_limit}."
                    )

    # 3. Comparisons checks (case-scoped analyzed comparisons & required proposed tests)
    analyzed_seen: set[str] = set()
    proposed_count = 0
    for comp in plan.comparisons_json:
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in valid_comparisons:
                errors.append(f"Analyzed comparison '{comp.comparison_id}' not found/visible in case-scoped ab_tests by as_of.")
            else:
                analyzed_seen.add(comp.comparison_id)
                expected_arms = set(valid_comparisons[comp.comparison_id])
                if not comp.arms or not set(comp.arms) <= expected_arms:
                    errors.append(
                        f"Analyzed comparison '{comp.comparison_id}' arms {comp.arms} do not match visible arms {sorted(expected_arms)}."
                    )
            if not comp.finding:
                errors.append(f"Analyzed comparison '{comp.comparison_id}' missing 'finding'.")
        elif comp.status == "proposed":
            proposed_count += 1
            if comp.comparison_id is not None:
                errors.append("Proposed comparison must have comparison_id=null.")
            if not comp.decision_rule:
                errors.append("Proposed comparison missing 'decision_rule'.")
            if test_feasibility is not None:
                if comp.estimated_cost_usd is None or abs(Decimal(str(comp.estimated_cost_usd)) - Decimal(str(test_feasibility["estimated_cost_usd"]))) > Decimal("0.01"):
                    errors.append(f"Proposed comparison estimated_cost_usd={comp.estimated_cost_usd} != expected {test_feasibility['estimated_cost_usd']}.")
                if comp.available_for_test_usd is None or abs(Decimal(str(comp.available_for_test_usd)) - plan.unallocated_budget_usd) > Decimal("0.01"):
                    errors.append(f"Proposed comparison available_for_test_usd={comp.available_for_test_usd} != unallocated_budget_usd={plan.unallocated_budget_usd}.")
                if comp.fits_budget is None or comp.fits_budget != bool(test_feasibility["fits_budget"]):
                    errors.append(f"Proposed comparison fits_budget={comp.fits_budget} != {test_feasibility['fits_budget']}.")
            elif comp.estimated_cost_usd is not None and comp.available_for_test_usd is not None:
                if abs(Decimal(str(comp.available_for_test_usd)) - plan.unallocated_budget_usd) > Decimal("0.01"):
                    errors.append(
                        f"Proposed comparison available_for_test_usd={comp.available_for_test_usd} "
                        f"!= unallocated_budget_usd={plan.unallocated_budget_usd}."
                    )
                if comp.fits_budget is not None:
                    expected_fits = Decimal(str(comp.estimated_cost_usd)) <= Decimal(str(comp.available_for_test_usd))
                    if comp.fits_budget != expected_fits:
                        errors.append(f"Proposed comparison fits_budget={comp.fits_budget} != {expected_fits}.")

    for exp_cid in expected_analyzed_comp_ids or []:
        if exp_cid in valid_comparisons and exp_cid not in analyzed_seen:
            errors.append(f"Requested/case-scoped visible comparison '{exp_cid}' is missing from comparisons_json.")
    if requires_proposed_comp and proposed_count == 0:
        errors.append("Requested follow-up/future A/B test proposal is missing ('status': 'proposed') from comparisons_json.")

    # 4. Creative recommendations checks
    if require_creative_rec and not plan.creative_recommendations_json:
        errors.append("Requested creative recommendation/edit is missing from creative_recommendations_json.")
    for rec in plan.creative_recommendations_json:
        if rec.ad_variant_id is not None and rec.ad_variant_id not in valid_ad_ids:
            errors.append(f"creative_recommendation references unknown ad_variant_id '{rec.ad_variant_id}'.")
        if rec.source_id is not None and rec.source_id not in valid_source_ids:
            errors.append(f"creative_recommendation references unknown/future source_id '{rec.source_id}'.")

    # 5. Evidence refs checks
    if not plan.evidence_refs_json:
        errors.append("evidence_refs_json must not be empty.")
    for ev in plan.evidence_refs_json:
        if ev.source_id not in valid_source_ids:
            errors.append(f"evidence_refs_json cites unknown or post-cutoff source_id '{ev.source_id}'.")

    # 6. Rationale non-empty & consistency
    if not plan.rationale or len(plan.rationale.strip()) < 10:
        errors.append("rationale must be a concise, non-empty explanation.")
    else:
        errors.extend(_check_rationale_contradictions(plan.rationale, plan, test_feasibility))

    return errors
