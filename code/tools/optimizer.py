"""Feasibility-first deterministic budget optimizer using SciPy MILP / LP."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from models import (
    CandidateEvaluation,
    MarketingRequest,
    ObjectiveType,
    QuestionIntent,
    SolverOutput,
)


def _to_cents(val: Decimal) -> int:
    return int((val * Decimal("100")).to_integral_value(rounding=ROUND_FLOOR))


def _cents_to_usd_number(cents: int) -> int | float:
    if cents % 100 == 0:
        return cents // 100
    return round(cents / 100.0, 2)


def solve_budget(
    request: MarketingRequest,
    candidates: list[CandidateEvaluation],
    intent: Optional[QuestionIntent] = None,
) -> SolverOutput:
    """
    Solve exact cent-level (or full-budget discrete reservation) constrained allocation.

    Guarantees:
    - Only candidates with is_eligible_for_funding=True can receive > $0.
    - Total allocation <= request.budget_usd.
    - Shared scope capacity sum_{i in scope} x_i <= scope.max_spend_usd.
    - Per-candidate effective cap x_i <= effective_cap_usd (ad_limits + remaining_capacity + explicit).
    - Positive marginal return required for net_value.
    - Unsupported funds remain in unallocated_budget_usd = budget_usd - sum(allocations).
    """
    budget_cents = max(0, _to_cents(request.budget_usd))
    eligible = [c for c in candidates if c.is_eligible_for_funding]

    if not eligible or budget_cents <= 0:
        return SolverOutput(
            allocations=[],
            unallocated_budget_usd=request.budget_usd,
            objective_value=Decimal("0"),
            binding_constraints=[],
            headroom_notes=["No eligible, guardrail-compliant candidates with remaining capacity at cutoff."],
            solver_status="no_eligible_candidates",
        )

    # Mode A: Mutually exclusive discrete bookings / indivisible blocks (P1 max_confirmed_outcomes + P2 net_value)
    has_indivisible = any(c.is_indivisible_block for c in eligible)
    if has_indivisible or (intent is not None and intent.mutually_exclusive_full_budget_reservations):
        return _solve_exclusive_reservations(request, eligible, intent)

    # Mode B: Integer-cents MILP with shared scope caps & per-candidate caps
    n = len(eligible)
    # Build objective coefficients per cent spent (maximize c_obj @ x)
    # Note: scipy.optimize.milp minimizes c @ x, so c = -gains
    gains: list[float] = []
    for idx, cand in enumerate(eligible):
        if request.objective in (ObjectiveType.COST_PER_OUTCOME, ObjectiveType.MAX_CONFIRMED_OUTCOMES):
            # Yield per dollar: Q / S
            y = float(cand.yield_per_dollar or Decimal("0"))
        elif request.objective == ObjectiveType.NET_VALUE:
            y = float(cand.net_value_per_dollar or Decimal("0"))
        else:
            raise ValueError(f"Unsupported objective: {request.objective}")
        # Tiny deterministic tie-breaker (1e-9) preferring lower index (sorted by scope_id, ad_id)
        gains.append(y - idx * 1e-9)

    c_vec = -np.array(gains, dtype=np.float64)

    # Variable upper bounds in cents
    ub_cents = np.array([max(0, _to_cents(cand.effective_cap_usd or request.budget_usd)) for cand in eligible], dtype=np.float64)
    lb_cents = np.zeros(n, dtype=np.float64)

    # Linear constraints: total budget + shared scope caps
    rows: list[np.ndarray] = []
    ub_rhs: list[float] = []
    constraint_names: list[str] = []

    # 1. Total budget constraint
    rows.append(np.ones(n, dtype=np.float64))
    ub_rhs.append(float(budget_cents))
    constraint_names.append("total_budget")

    # 2. Shared scope capacity constraints (prevent double-consumption across multiple ads in same scope)
    scope_indices: dict[str, list[int]] = {}
    scope_caps: dict[str, int] = {}
    for idx, cand in enumerate(eligible):
        scope_indices.setdefault(cand.scope_id, []).append(idx)
        if cand.scope_max_spend_usd is not None:
            scope_caps[cand.scope_id] = _to_cents(cand.scope_max_spend_usd)

    for sid, idxs in sorted(scope_indices.items()):
        if sid in scope_caps:
            vec = np.zeros(n, dtype=np.float64)
            for i in idxs:
                vec[i] = 1.0
            rows.append(vec)
            ub_rhs.append(float(scope_caps[sid]))
            constraint_names.append(f"scope_cap:{sid}")

    A = np.vstack(rows)
    constraints = LinearConstraint(A, -np.inf * np.ones(len(rows)), np.array(ub_rhs, dtype=np.float64))
    integrality = np.ones(n, dtype=int)  # Exact integer cents; prevents rounding cap breaches

    res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(lb_cents, ub_cents),
        constraints=constraints,
    )
    if not res.success:
        raise RuntimeError(f"Budget MILP failed ({res.status}): {res.message}")

    alloc_cents = [int(round(val)) for val in res.x]
    # Hard verification of constraints after integer solution
    total_alloc_cents = sum(alloc_cents)
    if total_alloc_cents > budget_cents:
        raise RuntimeError(f"Solver exceeded budget: {total_alloc_cents} > {budget_cents}")

    allocations: list[dict] = []
    for idx, cents in enumerate(alloc_cents):
        if cents > 0:
            cand = eligible[idx]
            allocations.append(
                {
                    "ad_variant_id": cand.ad_variant_id,
                    "scope": {"scope_id": cand.scope_id},
                    "allocation_usd": _cents_to_usd_number(cents),
                    "_cents": cents,
                }
            )

    # Sort funded allocations highest allocation first, then scope_id, ad_id
    allocations.sort(key=lambda x: (-x["_cents"], x["scope"]["scope_id"], x["ad_variant_id"]))
    for a in allocations:
        a.pop("_cents", None)

    binding: list[str] = []
    if total_alloc_cents == budget_cents:
        binding.append(f"Total request budget (${request.budget_usd}) fully utilized.")
    for sid, idxs in sorted(scope_indices.items()):
        if sid in scope_caps and sum(alloc_cents[i] for i in idxs) == scope_caps[sid]:
            binding.append(f"Scope {sid} cap (${_cents_to_usd_number(scope_caps[sid])}) reached.")
    for idx, cents in enumerate(alloc_cents):
        if cents > 0 and cents == int(ub_cents[idx]):
            cand = eligible[idx]
            if cand.active_limit_id:
                binding.append(f"Ad limit {cand.active_limit_id} for {cand.ad_variant_id} in {cand.scope_id} (${_cents_to_usd_number(cents)}) reached.")

    unallocated = request.budget_usd - (Decimal(total_alloc_cents) / Decimal("100"))
    obj_val = Decimal(str(-res.fun / 100.0)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)

    return SolverOutput(
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        objective_value=obj_val,
        binding_constraints=binding,
        headroom_notes=[],
        solver_status="optimal",
    )


def _solve_exclusive_reservations(
    request: MarketingRequest,
    eligible: list[CandidateEvaluation],
    intent: Optional[QuestionIntent],
) -> SolverOutput:
    """Choose at most one complete indivisible booking or full-budget reservation block."""
    best_cand: Optional[CandidateEvaluation] = None
    best_quote_usd = Decimal("0")
    best_score: Optional[Decimal] = None
    q_lower = request.question.lower()
    floor_whole = (
        (intent is not None and intent.floor_projected_outcomes)
        or any(c.is_indivisible_block for c in eligible)
        or ("round" in q_lower and "down" in q_lower)
        or ("whole outcome" in q_lower)
        or ("rounding down" in q_lower)
    )

    for cand in sorted(eligible, key=lambda c: (c.scope_id, c.ad_variant_id)):
        if cand.is_indivisible_block and cand.ad_max_spend_usd is not None:
            quote_usd = cand.ad_max_spend_usd
        else:
            quote_usd = request.budget_usd
        if quote_usd <= 0 or quote_usd > request.budget_usd:
            continue
        if cand.scope_max_spend_usd is not None and quote_usd > cand.scope_max_spend_usd:
            continue
        if cand.effective_cap_usd is not None and quote_usd > cand.effective_cap_usd:
            continue
        if cand.yield_per_dollar is None or cand.qualifying_outcomes is None or cand.spend_usd <= 0:
            continue

        raw_proj = (quote_usd * Decimal(cand.qualifying_outcomes)) / cand.spend_usd
        proj_q = raw_proj.to_integral_value(rounding=ROUND_FLOOR) if floor_whole else raw_proj

        if request.objective == ObjectiveType.MAX_CONFIRMED_OUTCOMES:
            if proj_q <= 0:
                continue
            score = proj_q
        elif request.objective == ObjectiveType.NET_VALUE:
            if cand.unit_value_usd is None:
                continue
            inc = cand.incentive_cost_usd or Decimal("0")
            score = proj_q * (cand.unit_value_usd - inc) - quote_usd
            if score <= 0:
                continue
        else:
            continue

        if (
            best_score is None
            or score > best_score
            or (score == best_score and quote_usd < best_quote_usd)
        ):
            best_score = score
            best_cand = cand
            best_quote_usd = quote_usd

    if best_cand is None or best_score is None:
        return SolverOutput(
            allocations=[],
            unallocated_budget_usd=request.budget_usd,
            objective_value=Decimal("0"),
            binding_constraints=["No discrete reservation option satisfies constraints with positive value."],
            solver_status="optimal_abstain",
        )

    quote_cents = _to_cents(best_quote_usd)
    alloc_usd = Decimal(quote_cents) / Decimal("100")
    unallocated = request.budget_usd - alloc_usd
    binding = [
        f"Mutually exclusive indivisible booking (${_cents_to_usd_number(quote_cents)}) assigned to {best_cand.ad_variant_id} in {best_cand.scope_id}."
    ]
    if best_cand.active_limit_id:
        binding.append(f"Signed limit {best_cand.active_limit_id} booked in full without partial splits.")
    if unallocated == 0:
        binding.append(f"Total request budget (${request.budget_usd}) fully utilized.")

    return SolverOutput(
        allocations=[
            {
                "ad_variant_id": best_cand.ad_variant_id,
                "scope": {"scope_id": best_cand.scope_id},
                "allocation_usd": _cents_to_usd_number(quote_cents),
            }
        ],
        unallocated_budget_usd=unallocated,
        objective_value=best_score.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        binding_constraints=binding,
        solver_status="optimal",
    )
