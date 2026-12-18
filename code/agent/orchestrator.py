"""Bounded hybrid LLM tool-calling orchestrator for CampaignIQ."""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from agent.model_adapter import ModelAdapter
from agent.prompts import INTENT_SYSTEM_PROMPT, REPAIR_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT
from agent.validator import validate_plan_hard
from config import Settings
from models import (
    AllocationItem,
    CampaignBrief,
    CampaignPlan,
    CandidateEvaluation,
    ComparisonEntry,
    CreativeRecommendationEntry,
    DecisionMetricEntry,
    EvidenceRefEntry,
    MarketingRequest,
    MetricStatus,
    ObjectiveType,
    PrimaryMetricOut,
    QuestionIntent,
    ScopeRef,
    SecondaryMetricOut,
    SolverOutput,
)
from runtime.tracing import CaseTracer
from tools.comparisons import (
    analyze_completed_comparisons,
    analyze_video_segments,
    get_peer_benchmarks,
)
from tools.media import inspect_copy, inspect_media
from tools.metrics import (
    build_candidate_evaluations,
    compute_test_feasibility,
    extract_bounded_uncertainty_spec,
    extract_question_signed_contributions,
    extract_question_test_pricing,
    forecast_outcomes_for_spend,
    max_tolerable_count,
    parse_signed_limit_terms,
    pool_delivery_metrics,
    stress_test_one_event,
)
from tools.optimizer import solve_budget
from tools.repository import ReadOnlyRepository


def _num(d: Optional[Decimal], decimals: int = 2) -> Optional[int | float]:
    if d is None:
        return None
    q = d.quantize(Decimal("1." + "0" * decimals), rounding=ROUND_HALF_UP)
    if q == q.to_integral_value():
        return int(q)
    return float(q)


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


def _parse_window_ms(window_str: Optional[str]) -> Optional[tuple[int, int]]:
    if not window_str:
        return None
    m = re.findall(r"(\d+):(\d+)", window_str)
    if len(m) >= 2:
        s_ms = (int(m[0][0]) * 60 + int(m[0][1])) * 1000
        e_ms = (int(m[1][0]) * 60 + int(m[1][1])) * 1000
        return (min(s_ms, e_ms), max(s_ms, e_ms))
    nums = re.findall(r"\d+", window_str)
    if len(nums) >= 2:
        a, b = int(nums[0]), int(nums[1])
        if b <= 120:
            return (a * 1000, b * 1000)
        return (a, b)
    return None


def _build_deterministic_decision_metrics(
    candidates: list[CandidateEvaluation],
    funded_keys: set[tuple[str, str]],
) -> list[DecisionMetricEntry]:
    entries: list[DecisionMetricEntry] = []
    ordered = sorted(
        candidates,
        key=lambda c: (
            0 if (c.ad_variant_id, c.scope_id) in funded_keys else 1,
            0 if c.is_eligible_for_funding else 1,
            c.scope_id,
            c.ad_variant_id,
        ),
    )
    for c in ordered:
        if not c.delivery_ids and (c.ad_variant_id, c.scope_id) not in funded_keys:
            continue
        entries.append(
            DecisionMetricEntry(
                ad_variant_id=c.ad_variant_id,
                scope=ScopeRef(scope_id=c.scope_id),
                spend_usd=_num(c.spend_usd),
                qualifying_outcomes=c.qualifying_outcomes,
                primary=PrimaryMetricOut(
                    name=c.primary.name,
                    value=_num(c.primary.value),
                    unit=c.primary.unit,
                    status=c.primary.status.value,
                ),
                secondary=SecondaryMetricOut(
                    name=c.secondary.name,
                    value=_num(c.secondary.value),
                    unit=c.secondary.unit,
                    status=c.secondary.status.value,
                    operator=c.secondary.operator.value,
                    limit=_num(c.secondary.limit),
                    meets_limit=c.secondary.meets_limit,
                    numerator=c.secondary.numerator,
                    denominator=c.secondary.denominator,
                ),
            )
        )
    return entries


class CampaignOrchestrator:
    """Explicit bounded state-machine agent with local Ollama primary + selective Groq fallback."""

    def __init__(
        self,
        repo: ReadOnlyRepository,
        settings: Settings,
        model_adapter: ModelAdapter,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.model = model_adapter

    def solve(self, request: MarketingRequest, tracer: Optional[CaseTracer] = None) -> CampaignPlan:
        def _trace(etype: str, name: str, **kw: Any) -> Optional[str]:
            if tracer is not None:
                return tracer.log_event(etype, name, **kw)
            return None

        t_case = time.perf_counter()
        _trace("case_start", "solve_case", inputs={"case_id": request.case_id, "as_of": request.as_of.isoformat()})

        # --- 1. INGEST & RETRIEVE_BASE ---
        t0 = time.perf_counter()
        brief = self.repo.get_campaign_brief(request.campaign_id)
        scopes = self.repo.list_case_scopes(request.case_id)
        scope_ids = [s.scope_id for s in scopes]
        catalog = self.repo.get_ad_catalog(request.campaign_id, include_peers=True)
        ads_by_id = {a.ad_id: a for a in catalog}
        client_ad_ids = {a.ad_id for a in catalog if a.ad_source == "campaign" and a.campaign_id == request.campaign_id}

        deliveries = self.repo.get_delivery_history(scope_ids, request.as_of)
        deliv_ids = [d.delivery_id for d in deliveries]
        outcomes = self.repo.get_outcome_reports(deliv_ids, request.as_of)
        secondaries = self.repo.get_secondary_reports(deliv_ids, request.as_of)
        active_limits, future_limits = self.repo.get_ad_limits(scope_ids, request.as_of)

        # Restrict completed comparisons strictly to case-scoped deliveries (prevents out-of-case arm hallucinations)
        completed_comps = analyze_completed_comparisons(
            self.repo, request, case_delivery_ids=deliv_ids, extra_delivery_ids=None
        )
        video_segments = analyze_video_segments(self.repo, deliv_ids, request.as_of)

        valid_source_ids: set[str] = {
            request.case_id,
            request.campaign_id,
            brief.source_file,
            *scope_ids,
            *[a.ad_id for a in catalog],
            *deliv_ids,
            *[r.report_id for r in outcomes],
            *[r.report_id for r in secondaries],
            *[lim.limit_id for lim in active_limits.values()],
            *[lim.limit_id for lst in future_limits.values() for lim in lst],
            *[sg["segment_report_id"] for sg in video_segments],
        }
        valid_comparisons: dict[str, list[str]] = {}
        for comp in completed_comps:
            valid_source_ids.add(comp["comparison_id"])
            valid_comparisons[comp["comparison_id"]] = [a["arm_id"] for a in comp["arms"]]
            for sid in comp["source_ids"]:
                valid_source_ids.add(sid)

        _trace(
            "tool_call",
            "retrieve_base_evidence",
            outputs_summary={
                "scopes": len(scopes),
                "deliveries": len(deliveries),
                "outcomes": len(outcomes),
                "secondaries": len(secondaries),
                "active_limits": len(active_limits),
                "completed_comps": len(completed_comps),
                "video_segments": len(video_segments),
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

        # --- 2. INITIAL CANDIDATES & MODEL_INTENT ---
        initial_candidates = build_candidate_evaluations(
            request=request,
            scopes=scopes,
            ads_by_id=ads_by_id,
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondaries,
            active_limits=active_limits,
            future_limits=future_limits,
            intent=None,
        )
        intent_context = self._build_intent_context(
            request=request,
            brief=brief,
            scopes=scopes,
            catalog=catalog,
            deliveries=deliveries,
            initial_candidates=initial_candidates,
            active_limits=active_limits,
            future_limits=future_limits,
            completed_comps=completed_comps,
            video_segments=video_segments,
        )

        # Selective Groq routing for difficult net_value without CSV outcome_value_usd
        is_difficult_net_value = (
            request.objective == ObjectiveType.NET_VALUE and request.outcome_value_usd is None
        )

        if self.settings.diagnostic_offline:
            intent = self._sanitize_intent(
                QuestionIntent(),
                request=request,
                active_limits=active_limits,
                scopes=scopes,
                client_ad_ids=client_ad_ids,
                deliveries=deliveries,
                completed_comps=completed_comps,
            )
            requested_tools: list[dict[str, Any]] = []
            _trace("model_call", "diagnostic_offline_intent_skip", status="skipped_offline")
        else:
            t1 = time.perf_counter()
            intent_resp = self.model.generate_json(
                system_prompt=INTENT_SYSTEM_PROMPT,
                user_prompt=_compact_json(intent_context),
                case_id=request.case_id,
                phase="intent",
                temperature=0.0,
                prefer_fallback=False,
                max_tokens=1000,
            )
            parsed_intent = intent_resp["parsed"]
            if not isinstance(parsed_intent, dict):
                parsed_intent = {}
            intent = self._sanitize_intent(
                self._parse_intent_safe(parsed_intent),
                request=request,
                active_limits=active_limits,
                scopes=scopes,
                client_ad_ids=client_ad_ids,
                deliveries=deliveries,
                completed_comps=completed_comps,
            )
            requested_tools = list(parsed_intent.get("requested_tools") or [])
            _trace(
                "model_call",
                "model_intent",
                outputs_summary={"intent": intent.model_dump(), "requested_tools": requested_tools},
                usage=intent_resp.get("usage"),
                duration_ms=(time.perf_counter() - t1) * 1000.0,
            )

            # Escalate intent extraction to Groq fallback ONLY if net_value still lacks deterministic unit values
            if is_difficult_net_value and not intent.per_ad_unit_value_usd and self.model.has_fallback():
                t1b = time.perf_counter()
                fb_intent_resp = self.model.generate_json(
                    system_prompt=INTENT_SYSTEM_PROMPT,
                    user_prompt=_compact_json(intent_context),
                    case_id=request.case_id,
                    phase="intent_fallback",
                    temperature=0.0,
                    prefer_fallback=True,
                    max_tokens=800,
                )
                parsed_fb = fb_intent_resp["parsed"]
                if not isinstance(parsed_fb, dict):
                    parsed_fb = {}
                intent = self._sanitize_intent(
                    self._parse_intent_safe(parsed_fb),
                    request=request,
                    active_limits=active_limits,
                    scopes=scopes,
                    client_ad_ids=client_ad_ids,
                    deliveries=deliveries,
                    completed_comps=completed_comps,
                )
                requested_tools = list(parsed_fb.get("requested_tools") or requested_tools)
                _trace(
                    "model_call",
                    "model_intent_fallback",
                    outputs_summary={"intent": intent.model_dump(), "requested_tools": requested_tools},
                    usage=fb_intent_resp.get("usage"),
                    duration_ms=(time.perf_counter() - t1b) * 1000.0,
                )

        # --- 3. TOOL_LOOP (bounded) ---
        tool_results: dict[str, Any] = {
            "completed_comparisons": completed_comps,
            "video_segments": video_segments,
            "copy_inspections": {},
            "media_inspections": {},
            "peer_benchmarks": None,
            "extra_calculations": [],
        }

        calls_used = 0
        for tcall in requested_tools:
            if calls_used >= self.settings.max_calls_per_case:
                break
            if not isinstance(tcall, dict):
                continue
            tname = str(tcall.get("tool_name", ""))
            targs = tcall.get("args") or {}
            t_tool = time.perf_counter()
            res = self._dispatch_tool(
                tname=tname,
                targs=targs,
                request=request,
                deliveries=deliveries,
                outcomes=outcomes,
                secondaries=secondaries,
                initial_candidates=initial_candidates,
                video_segments=video_segments,
                tool_results=tool_results,
                valid_source_ids=valid_source_ids,
            )
            calls_used += 1
            _trace(
                "tool_call",
                tname,
                inputs=targs,
                outputs_summary=res if not isinstance(res, list) else f"{len(res)} items",
                duration_ms=(time.perf_counter() - t_tool) * 1000.0,
            )

        for aid in intent.media_ad_ids[:3]:
            if calls_used >= self.settings.max_calls_per_case:
                break
            if aid in ads_by_id and aid not in tool_results["media_inspections"]:
                t_tool = time.perf_counter()
                w_ms = _parse_window_ms(intent.requested_video_window)
                if w_ms is None:
                    w_ms = self._best_segment_window_for_ad(aid, deliveries, video_segments)
                mres = inspect_media(
                    self.repo,
                    self.settings,
                    aid,
                    model_adapter=self.model,
                    requested_window_ms=w_ms,
                    question=request.question,
                    case_id=request.case_id,
                )
                tool_results["media_inspections"][aid] = mres
                calls_used += 1
                _trace(
                    "tool_call",
                    "inspect_media",
                    inputs={"ad_id": aid, "window_ms": w_ms},
                    outputs_summary={"status": mres.get("status"), "cache_hit": mres.get("cache_hit")},
                    duration_ms=(time.perf_counter() - t_tool) * 1000.0,
                )

        if intent.requires_peer_benchmark and tool_results["peer_benchmarks"] is None:
            t_tool = time.perf_counter()
            pb = get_peer_benchmarks(self.repo, request)
            tool_results["peer_benchmarks"] = pb
            for p in pb:
                valid_source_ids.add(p["ad_id"])
                for d in p.get("deliveries", []):
                    valid_source_ids.add(d["delivery_id"])
                    if d.get("scope_id"):
                        valid_source_ids.add(d["scope_id"])
                    for o in d.get("outcomes", []):
                        valid_source_ids.add(o["report_id"])
                    for sr in d.get("secondary_reports", []):
                        valid_source_ids.add(sr["report_id"])
                    for sg in d.get("video_segments", []):
                        valid_source_ids.add(sg["segment_report_id"])
            _trace("tool_call", "get_peer_benchmarks", outputs_summary={"peers": len(pb)}, duration_ms=(time.perf_counter() - t_tool) * 1000.0)

        if intent.requires_counterfactual_or_stress_test and not any(
            x.get("tool") == "compute_stress_test" for x in tool_results["extra_calculations"]
        ):
            st_rows = self._compute_candidates_stress_tests(request, initial_candidates)
            if st_rows:
                tool_results["extra_calculations"].append({"tool": "compute_stress_test", "result": st_rows})
                _trace("tool_call", "compute_stress_test", outputs_summary={"candidates_tested": len(st_rows)})

        bu_spec = extract_bounded_uncertainty_spec(
            request.question, request.secondary_operator, request.secondary_limit_pct
        )
        if bu_spec is not None:
            tool_results["extra_calculations"].append({"tool": "bounded_uncertainty", "result": bu_spec})

        # --- 4. METRICS_AND_CANDIDATES + SOLVER ---
        t_solve = time.perf_counter()
        candidates = build_candidate_evaluations(
            request=request,
            scopes=scopes,
            ads_by_id=ads_by_id,
            deliveries=deliveries,
            outcome_reports=outcomes,
            secondary_reports=secondaries,
            active_limits=active_limits,
            future_limits=future_limits,
            intent=intent,
            media_observations=tool_results["media_inspections"] if tool_results["media_inspections"] else None,
        )
        if any(c.is_indivisible_block for c in candidates) or intent.mutually_exclusive_full_budget_reservations:
            from decimal import ROUND_FLOOR
            proj_rows = []
            for c in candidates:
                if c.is_eligible_for_funding and c.qualifying_outcomes and c.spend_usd > 0:
                    q_amt = c.ad_max_spend_usd if (c.is_indivisible_block and c.ad_max_spend_usd is not None) else request.budget_usd
                    pq = int(((q_amt * Decimal(c.qualifying_outcomes)) / c.spend_usd).to_integral_value(rounding=ROUND_FLOOR))
                    row = {"ad_id": c.ad_variant_id, "scope_id": c.scope_id, "quote_usd": float(q_amt), "hist_q": c.qualifying_outcomes, "hist_spend": float(c.spend_usd), "projected_whole_outcomes": pq}
                    if c.unit_value_usd is not None:
                        inc = c.incentive_cost_usd or Decimal("0")
                        row["net_value_usd"] = round(float(Decimal(pq) * (c.unit_value_usd - inc) - q_amt), 2)
                    proj_rows.append(row)
            if proj_rows:
                tool_results["extra_calculations"].append({"tool": "booking_projections", "result": proj_rows})
        solver_output = solve_budget(request=request, candidates=candidates, intent=intent)
        _trace(
            "solver_run",
            "solve_budget",
            outputs_summary={
                "allocations": solver_output.allocations,
                "unallocated_budget_usd": str(solver_output.unallocated_budget_usd),
                "solver_status": solver_output.solver_status,
            },
            duration_ms=(time.perf_counter() - t_solve) * 1000.0,
        )

        test_feasibility: Optional[dict[str, Any]] = None
        if intent.future_test_arm_costs_usd:
            test_feasibility = compute_test_feasibility(
                arm_costs_usd=[Decimal(str(x)) for x in intent.future_test_arm_costs_usd],
                one_time_fees_usd=Decimal(str(intent.future_test_one_time_fees_usd)),
                available_for_test_usd=solver_output.unallocated_budget_usd,
                as_of=request.as_of,
                decision_deadline=request.decision_deadline,
                delivery_days=intent.future_test_delivery_days,
                reporting_lag_days=intent.future_test_reporting_lag_days,
            )
            tool_results["extra_calculations"].append({"tool": "compute_test_feasibility", "result": test_feasibility})

        q_low = request.question.lower()
        ab_question_cues = (
            "a/b", "ab test", "ab report", "comparison", "compare", "isolated",
            "isolate", "credit", "past readout", "historical test", "both completed arms",
            "both arms", "translation", "which edit", "did the",
        )
        expected_analyzed_comp_ids = (
            [c["comparison_id"] for c in completed_comps]
            if completed_comps and (intent.requires_ab_comparison or any(k in q_low for k in ab_question_cues))
            else []
        )
        has_settled_zero = any(
            c.outcome_status == MetricStatus.CONFIRMED and c.qualifying_outcomes == 0
            for c in candidates
        )
        conditional_zero_only = "only if the current cohort has a settled count of zero" in q_low and not has_settled_zero
        requires_proposed_comp = (not conditional_zero_only) and (
            bool(test_feasibility is not None)
            or (
                any(k in q_low for k in ("propose a", "propose one follow-up", "recommend a ", "design a ", "assess a separate test", "what a/b test"))
                and any(k in q_low for k in ("test", "a/b", "comparison", "experiment"))
                and "book at most one" not in q_low
            )
            or (
                intent.requires_future_test_proposal
                and any(k in q_low for k in ("propose", "recommend a", "design a", "follow-up", "future test", "next test", "assess a separate test", "what a/b test"))
            )
        )
        require_creative_rec = bool(
            intent.requires_new_creative_brief
            or any(
                k in q_low
                for k in (
                    "recommend a new",
                    "recommend what",
                    "propose one follow-up",
                    "creative edit",
                    "new creative",
                    "opening edit",
                    "recommend a single",
                    "suggest a controlled",
                    "what to bring into the opening",
                    "cite the specific timestamp, image detail, or line of copy",
                )
            )
        )

        locked_allocs = [AllocationItem.model_validate(a) for a in solver_output.allocations]
        funded_keys = {(a.ad_variant_id, a.scope.scope_id) for a in locked_allocs}
        det_metrics = _build_deterministic_decision_metrics(candidates, funded_keys)

        valid_scope_ids = {s.scope_id for s in scopes}
        eligible_scope_ids = {s.scope_id for s in scopes if s.eligible is True}
        valid_ad_ids = set(ads_by_id.keys())

        if self.settings.diagnostic_offline:
            plan = self._build_offline_diagnostic_plan(
                request, brief, candidates, solver_output, locked_allocs, det_metrics, valid_source_ids
            )
            _trace("case_end", "diagnostic_offline_complete", duration_ms=(time.perf_counter() - t_case) * 1000.0)
            return plan

        # --- 5. MODEL_SYNTHESIS + HARD_VALIDATE + SELECTIVE GROQ REPAIR ---
        synth_payload = self._build_synthesis_context(
            request=request,
            brief=brief,
            scopes=scopes,
            candidates=candidates,
            solver_output=solver_output,
            det_metrics=det_metrics,
            tool_results=tool_results,
            valid_source_ids=sorted(valid_source_ids),
            intent=intent,
        )

        # Prefer Groq directly on complex multi-flag or reservation net_value cases if available
        prefer_fb_synth = bool(
            intent.mutually_exclusive_full_budget_reservations
            or (is_difficult_net_value and bool(intent.per_ad_unit_value_usd))
        )

        t_syn = time.perf_counter()
        syn_resp = self.model.generate_json(
            system_prompt=SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=_compact_json(synth_payload),
            case_id=request.case_id,
            phase="synthesis",
            temperature=0.0,
            prefer_fallback=prefer_fb_synth,
            max_tokens=900,
        )
        _trace(
            "model_call",
            "model_synthesis",
            usage=syn_resp.get("usage"),
            duration_ms=(time.perf_counter() - t_syn) * 1000.0,
        )

        plan = self._assemble_plan(
            request=request,
            locked_allocs=locked_allocs,
            solver_output=solver_output,
            det_metrics=det_metrics,
            raw_synthesis=syn_resp["parsed"],
            has_test_pricing=bool(test_feasibility is not None),
            test_feasibility=test_feasibility,
            valid_ad_ids=valid_ad_ids,
        )

        errors = validate_plan_hard(
            plan=plan,
            request=request,
            candidates=candidates,
            solver_output=solver_output,
            valid_source_ids=valid_source_ids,
            valid_comparisons=valid_comparisons,
            valid_ad_ids=valid_ad_ids,
            valid_scope_ids=valid_scope_ids,
            eligible_scope_ids=eligible_scope_ids,
            client_ad_ids=client_ad_ids,
            expected_analyzed_comp_ids=expected_analyzed_comp_ids,
            requires_proposed_comp=requires_proposed_comp,
            test_feasibility=test_feasibility,
            require_creative_rec=require_creative_rec,
        )
        _trace("validation", "hard_validate_initial", outputs_summary={"errors": errors}, status="ok" if not errors else "failed")

        repair_attempt = 0
        while errors and repair_attempt < self.settings.max_retries:
            repair_attempt += 1
            t_rep = time.perf_counter()
            repair_ctx = {
                "validation_errors": errors,
                "valid_source_ids": synth_payload["valid_source_ids"],
                "valid_comparisons": valid_comparisons,
                "required_analyzed_comp_ids": expected_analyzed_comp_ids,
                "requires_proposed_comp": requires_proposed_comp,
                "test_feasibility": test_feasibility,
                "require_creative_rec": require_creative_rec,
                "media_hints": synth_payload["tools"].get("media"),
                "video_segment_hints": synth_payload["tools"].get("video_segments"),
                "evidence_rows": synth_payload["evidence_rows"][:8],
                "previous_output": {
                    "rationale": plan.rationale,
                    "evidence_refs_json": [x.model_dump() for x in plan.evidence_refs_json],
                    "creative_recommendations_json": [x.model_dump() for x in plan.creative_recommendations_json],
                    "comparisons_json": [x.model_dump() for x in plan.comparisons_json],
                },
            }
            # Escalate repairs to Groq free-tier fallback when available (respecting cooldown)
            rep_resp = self.model.generate_json(
                system_prompt=REPAIR_SYSTEM_PROMPT,
                user_prompt=_compact_json(repair_ctx),
                case_id=request.case_id,
                phase=f"repair_{repair_attempt}",
                temperature=0.0,
                prefer_fallback=self.model.has_fallback(),
                max_tokens=1000,
            )
            plan = self._assemble_plan(
                request=request,
                locked_allocs=locked_allocs,
                solver_output=solver_output,
                det_metrics=det_metrics,
                raw_synthesis=rep_resp["parsed"],
                has_test_pricing=bool(test_feasibility is not None),
                test_feasibility=test_feasibility,
                valid_ad_ids=valid_ad_ids,
            )
            errors = validate_plan_hard(
                plan=plan,
                request=request,
                candidates=candidates,
                solver_output=solver_output,
                valid_source_ids=valid_source_ids,
                valid_comparisons=valid_comparisons,
                valid_ad_ids=valid_ad_ids,
                valid_scope_ids=valid_scope_ids,
                eligible_scope_ids=eligible_scope_ids,
                client_ad_ids=client_ad_ids,
                expected_analyzed_comp_ids=expected_analyzed_comp_ids,
                requires_proposed_comp=requires_proposed_comp,
                test_feasibility=test_feasibility,
                require_creative_rec=require_creative_rec,
            )
            _trace(
                "repair",
                f"repair_{repair_attempt}",
                outputs_summary={"remaining_errors": errors},
                usage=rep_resp.get("usage"),
                status="ok" if not errors else "failed",
                duration_ms=(time.perf_counter() - t_rep) * 1000.0,
            )

        if errors:
            raise RuntimeError(f"Case {request.case_id} failed hard validation after {repair_attempt} repairs: {errors}")

        _trace(
            "case_end",
            "solve_complete",
            outputs_summary={"allocations": len(plan.allocations_json), "unallocated": str(plan.unallocated_budget_usd)},
            duration_ms=(time.perf_counter() - t_case) * 1000.0,
        )
        return plan

    @staticmethod
    def _sanitize_intent(
        intent: QuestionIntent,
        *,
        request: MarketingRequest,
        active_limits: dict[Any, Any],
        scopes: list[Any],
        client_ad_ids: Optional[set[str]] = None,
        deliveries: Optional[list[Any]] = None,
        completed_comps: Optional[list[dict[str, Any]]] = None,
    ) -> QuestionIntent:
        """Deterministically enrich and validate intent (P1 bookings, P2 contributions, P3 test pricing, P4 media)."""
        q_lower = request.question.lower()
        ad_set = client_ad_ids or set()
        if request.objective != ObjectiveType.NET_VALUE:
            intent.per_ad_unit_value_usd = {}
            intent.per_ad_incentive_cost_usd = {}
        if request.objective not in (ObjectiveType.NET_VALUE, ObjectiveType.MAX_CONFIRMED_OUTCOMES):
            intent.mutually_exclusive_full_budget_reservations = False

        # Deterministic P2 net_value enrichment from active signed ad_limits + signed question terms
        if request.objective == ObjectiveType.NET_VALUE and request.outcome_value_usd is None:
            merged_uv = dict(intent.per_ad_unit_value_usd)
            q_contribs = extract_question_signed_contributions(request.question, request.as_of, ad_set)
            for aid, val in q_contribs.items():
                merged_uv[aid] = float(val)
            for (_, aid), lim in active_limits.items():
                _, lim_uv = parse_signed_limit_terms(lim)
                if lim_uv is not None:
                    merged_uv[aid] = float(lim_uv)
            intent.per_ad_unit_value_usd = merged_uv

        # Drop confused explicit_candidate_caps_usd matching active_limits.remaining_capacity or existing caps
        cleaned_caps: dict[str, float] = {}
        scope_caps = {s.scope_id: float(s.max_spend_usd) for s in scopes if s.max_spend_usd is not None}
        for key, val in intent.explicit_candidate_caps_usd.items():
            if "|" not in key:
                continue
            aid, sid = key.split("|", 1)
            lim = active_limits.get((sid, aid))
            if lim is not None:
                if lim.remaining_capacity is not None and abs(float(val) - float(lim.remaining_capacity)) < 0.01:
                    continue
                if abs(float(val) - float(lim.max_spend_usd)) < 0.01:
                    continue
            if sid in scope_caps and abs(float(val) - scope_caps[sid]) < 0.01:
                continue
            int_str = str(int(val)) if float(val).is_integer() else str(val)
            if int_str in request.question:
                cleaned_caps[key] = val
        intent.explicit_candidate_caps_usd = cleaned_caps

        intent.explicit_excluded_ad_ids = [
            aid for aid in intent.explicit_excluded_ad_ids if aid in request.question
        ]
        intent.explicit_excluded_scope_ids = [
            sid for sid in intent.explicit_excluded_scope_ids if sid in request.question
        ]

        # Deterministic P1 & P2 indivisible / exclusive booking detection & outcome rounding
        has_indiv_limit = any(parse_signed_limit_terms(lim)[0] for lim in active_limits.values())
        exclusive_cues = (
            "at most one",
            "no partial block",
            "full-budget",
            "full budget alternative",
            "mutually exclusive",
            "choose the better",
            "choose one of the two current fixed",
            "which ad should fill",
            "reserve one",
            "only one ad",
            "indivisible",
        )
        if has_indiv_limit or any(c in q_lower for c in exclusive_cues):
            if request.objective in (ObjectiveType.NET_VALUE, ObjectiveType.MAX_CONFIRMED_OUTCOMES):
                intent.mutually_exclusive_full_budget_reservations = True
        elif intent.mutually_exclusive_full_budget_reservations:
            intent.mutually_exclusive_full_budget_reservations = False

        if ("round" in q_lower and "down" in q_lower) or "whole outcome" in q_lower or "rounding down" in q_lower:
            intent.floor_projected_outcomes = True

        # Deterministic P3 experiment economics extraction (2 arms + setup fee)
        det_tp = extract_question_test_pricing(request.question)
        if det_tp["arm_costs_usd"]:
            intent.future_test_arm_costs_usd = det_tp["arm_costs_usd"]
            intent.future_test_one_time_fees_usd = det_tp["one_time_fees_usd"]
            intent.requires_future_test_proposal = True
        else:
            lim_txt = " ".join((l.reason or "").lower() for l in active_limits.values())
            has_test_price_cue = any(w in (q_lower + " " + lim_txt) for w in ("per arm", "for each arm", "per-arm", "setup fee", "costs $"))
            if intent.future_test_arm_costs_usd and not has_test_price_cue:
                intent.future_test_arm_costs_usd = []

        # Ensure media inspection triggers for visual store-address / creative compliance locks
        if ("displays no other store address" in q_lower or "shows the correct location" in q_lower) and deliveries:
            elig_sids = {s.scope_id for s in scopes if s.eligible is True}
            media_aids = list(dict.fromkeys([*intent.media_ad_ids, *(d.ad_id for d in deliveries if d.scope_id in elig_sids)]))
            intent.media_ad_ids = media_aids[:3]
            intent.requires_media_inspection = True

        if completed_comps and any(k in q_lower for k in ("a/b", "comparison", "isolated", "isolate", "translation", "past readout")):
            intent.requires_ab_comparison = True
        return intent

    @staticmethod
    def _best_segment_window_for_ad(
        ad_id: str,
        deliveries: list[Any],
        video_segments: list[dict[str, Any]],
    ) -> Optional[tuple[int, int]]:
        ad_dids = {d.delivery_id for d in deliveries if d.ad_id == ad_id}
        ad_segs = [s for s in video_segments if s.get("delivery_id") in ad_dids]
        if not ad_segs:
            return None
        best = max(ad_segs, key=lambda s: (s.get("cta_clicks") or 0, -(s.get("segment_start_ms") or 0)))
        return (int(best["segment_start_ms"]), int(best["segment_end_ms"]))

    @staticmethod
    def _parse_intent_safe(parsed: Any) -> QuestionIntent:
        if not isinstance(parsed, dict):
            return QuestionIntent()
        raw = parsed.get("intent") if isinstance(parsed.get("intent"), dict) else parsed
        try:
            return QuestionIntent.model_validate(raw)
        except Exception:
            return QuestionIntent()

    @staticmethod
    def _compute_candidates_stress_tests(
        request: MarketingRequest,
        candidates: list[CandidateEvaluation],
    ) -> list[dict[str, Any]]:
        rows: list[list[Any]] = []
        for c in candidates:
            if c.secondary.numerator is not None and c.secondary.denominator is not None and c.secondary.denominator > 0:
                if not c.scope_eligible and c.secondary.meets_limit is not True:
                    continue
                st = stress_test_one_event(
                    numerator=c.secondary.numerator,
                    denominator=c.secondary.denominator,
                    delta_num=1,
                    delta_den=0,
                    operator=request.secondary_operator,
                    limit_pct=request.secondary_limit_pct,
                )
                max_tol = max_tolerable_count(
                    c.secondary.denominator, request.secondary_operator, request.secondary_limit_pct
                )
                rows.append(
                    [
                        c.ad_variant_id,
                        c.scope_id,
                        c.secondary.numerator,
                        c.secondary.denominator,
                        round(st["new_rate_pct"], 2) if st["new_rate_pct"] is not None else None,
                        st["meets_limit"],
                        max_tol,
                    ]
                )
        rows.sort(key=lambda r: -int(r[3]))
        return rows[:6]

    def _dispatch_tool(
        self,
        *,
        tname: str,
        targs: dict[str, Any],
        request: MarketingRequest,
        deliveries: list[Any],
        outcomes: list[Any],
        secondaries: list[Any],
        initial_candidates: list[CandidateEvaluation],
        video_segments: list[dict[str, Any]],
        tool_results: dict[str, Any],
        valid_source_ids: set[str],
    ) -> Any:
        # Normalize signature-like names e.g. "inspect_media(ad_id, window)" -> "inspect_media"
        tname = tname.split("(", 1)[0].strip()
        if tname == "inspect_copy":
            ad_list = (
                targs.get("ad_ids")
                if isinstance(targs.get("ad_ids"), list)
                else (targs.get("ads") if isinstance(targs.get("ads"), list) else [targs.get("ad_id", "")])
            )
            results = []
            for raw_aid in ad_list[:4]:
                aid = str(raw_aid).strip()
                if not aid:
                    continue
                res = inspect_copy(self.repo, aid)
                tool_results["copy_inspections"][aid] = res
                results.append(res)
            return results[0] if len(results) == 1 else results
        if tname == "inspect_media":
            ad_list = targs.get("ad_ids") if isinstance(targs.get("ad_ids"), list) else [targs.get("ad_id", "")]
            w_ms = _parse_window_ms(targs.get("window"))
            last_res: Any = {}
            for raw_aid in ad_list[:3]:
                aid = str(raw_aid).strip()
                if not aid:
                    continue
                eff_w = w_ms or self._best_segment_window_for_ad(aid, deliveries, video_segments)
                res = inspect_media(
                    self.repo,
                    self.settings,
                    aid,
                    model_adapter=self.model,
                    requested_window_ms=eff_w,
                    question=request.question,
                    case_id=request.case_id,
                )
                tool_results["media_inspections"][aid] = res
                last_res = {"status": res.get("status"), "media_metadata": res.get("media_metadata"), "visual_observation": res.get("visual_observation")}
            return last_res
        if tname == "get_peer_benchmarks":
            pb = get_peer_benchmarks(self.repo, request)
            tool_results["peer_benchmarks"] = pb
            for p in pb:
                valid_source_ids.add(p["ad_id"])
                for d in p.get("deliveries", []):
                    valid_source_ids.add(d["delivery_id"])
                    if d.get("scope_id"):
                        valid_source_ids.add(d["scope_id"])
                    for o in d.get("outcomes", []):
                        valid_source_ids.add(o["report_id"])
                    for sr in d.get("secondary_reports", []):
                        valid_source_ids.add(sr["report_id"])
                    for sg in d.get("video_segments", []):
                        valid_source_ids.add(sg["segment_report_id"])
            return {"peer_count": len(pb)}
        if tname == "analyze_video_segments":
            d_ids = targs.get("delivery_ids") or [d.delivery_id for d in deliveries]
            segs = analyze_video_segments(self.repo, d_ids, request.as_of)
            for sg in segs:
                valid_source_ids.add(sg["segment_report_id"])
            tool_results["video_segments"] = segs
            return segs
        if tname == "pool_deliveries":
            d_ids = set(targs.get("delivery_ids") or [])
            if not d_ids:
                return {"skipped": "no delivery_ids supplied"}
            sub = [d for d in deliveries if d.delivery_id in d_ids]
            res = pool_delivery_metrics(
                sub, outcomes, secondaries, request.success_event, request.secondary_metric, request.secondary_operator, request.secondary_limit_pct, request.as_of
            )
            tool_results["extra_calculations"].append({"tool": "pool_deliveries", "args": targs, "result": res})
            return res
        if tname == "compute_stress_test":
            if not targs.get("denominator"):
                return {"skipped": "no denominator supplied"}
            res = stress_test_one_event(
                numerator=int(targs.get("numerator", 0)),
                denominator=int(targs.get("denominator", 1)),
                delta_num=int(targs.get("delta_num", 1)),
                delta_den=int(targs.get("delta_den", 0)),
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
            )
            max_tol = max_tolerable_count(int(targs.get("denominator", 1)), request.secondary_operator, request.secondary_limit_pct)
            res["max_tolerable_count"] = max_tol
            tool_results["extra_calculations"].append({"stress_test": res})
            return res
        if tname == "compute_forecast":
            if not targs.get("proposed_spend_usd") or not targs.get("historical_spend_usd"):
                return {"skipped": "missing proposed_spend_usd or historical_spend_usd"}
            proj = forecast_outcomes_for_spend(
                proposed_spend_usd=Decimal(str(targs.get("proposed_spend_usd", 0))),
                historical_spend_usd=Decimal(str(targs.get("historical_spend_usd", 1))),
                historical_outcomes=int(targs.get("historical_outcomes", 0)),
                floor_whole=bool(targs.get("floor_whole", False)),
            )
            res = {"projected_outcomes": float(proj) if proj is not None else None}
            tool_results["extra_calculations"].append({"forecast": res})
            return res
        if tname == "compute_test_feasibility":
            if not targs.get("arm_costs_usd"):
                return {"skipped": "no arm_costs_usd supplied"}
            avail = Decimal(str(targs.get("available_for_test_usd", request.budget_usd)))
            res = compute_test_feasibility(
                arm_costs_usd=[Decimal(str(x)) for x in (targs.get("arm_costs_usd") or [])],
                one_time_fees_usd=Decimal(str(targs.get("one_time_fees_usd", 0))),
                available_for_test_usd=avail,
                as_of=request.as_of,
                decision_deadline=request.decision_deadline,
                delivery_days=targs.get("delivery_days"),
                reporting_lag_days=targs.get("reporting_lag_days"),
            )
            tool_results["extra_calculations"].append({"test_feasibility": res})
            return res
        return {"warning": f"Unknown tool '{tname}' ignored."}

    @staticmethod
    def _build_intent_context(
        *,
        request: MarketingRequest,
        brief: CampaignBrief,
        scopes: list[Any],
        catalog: list[Any],
        deliveries: list[Any],
        initial_candidates: list[CandidateEvaluation],
        active_limits: dict[Any, Any],
        future_limits: dict[Any, Any],
        completed_comps: list[dict[str, Any]],
        video_segments: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Compact payload tailored for 4096-token context
        camp_ads = [a for a in catalog if a.ad_source == "campaign"]
        peer_ads = [a for a in catalog if a.ad_source == "peer"]
        return {
            "request": {k: v for k, v in request.model_dump(mode="json").items() if v is not None},
            "brief": {
                "title": brief.title,
                "qualifying_outcome": brief.qualifying_outcome_text,
                "testing_allowance_usd": str(brief.testing_allowance_usd) if brief.testing_allowance_usd else None,
            },
            "scopes": [
                [s.scope_id, s.region or s.country, s.audience, s.os, s.language, s.eligible, float(s.max_spend_usd) if s.max_spend_usd is not None else None]
                for s in scopes
            ],
            "scope_cols": ["scope_id", "region", "audience", "os", "lang", "eligible", "max_usd"],
            "ads": [
                {"ad_id": a.ad_id, "copy": (a.ad_copy or "")[:140], "cta": a.cta, "media": len(a.media_paths)}
                for a in camp_ads
            ],
            "peer_ad_ids": [a.ad_id for a in peer_ads],
            "cand_cols": ["ad_id", "scope_id", "spend", "outcomes", "p_status", "s_num", "s_den", "s_status", "meets", "d_ids"],
            "candidates": [
                [
                    c.ad_variant_id,
                    c.scope_id,
                    float(c.spend_usd),
                    c.qualifying_outcomes,
                    c.primary.status.value,
                    c.secondary.numerator,
                    c.secondary.denominator,
                    c.secondary.status.value,
                    c.secondary.meets_limit,
                    c.delivery_ids,
                ]
                for c in initial_candidates
                if c.delivery_ids
            ],
            "active_limits": [
                [v.limit_id, v.scope_id, v.ad_id, float(v.max_spend_usd), v.remaining_capacity, v.reason[:80]]
                for v in active_limits.values()
            ],
            "future_limits": [
                [v.limit_id, v.scope_id, v.ad_id, v.effective_on.isoformat(), float(v.max_spend_usd)]
                for lst in future_limits.values()
                for v in lst
            ],
            "ab_test_ids": [c["comparison_id"] for c in completed_comps],
            "video_segments_top": [
                [s["segment_report_id"], s["delivery_id"], s["timestamp_range"], s["playbacks_at_start"], s["cta_clicks"]]
                for s in sorted(video_segments, key=lambda x: -(x.get("cta_clicks") or 0))[:8]
            ],
            "tools": [
                "inspect_copy",
                "inspect_media",
                "get_peer_benchmarks",
                "analyze_video_segments",
                "pool_deliveries",
                "compute_stress_test",
                "compute_forecast",
                "compute_test_feasibility",
            ],
        }

    @staticmethod
    def _build_synthesis_context(
        *,
        request: MarketingRequest,
        brief: CampaignBrief,
        scopes: list[Any],
        candidates: list[CandidateEvaluation],
        solver_output: SolverOutput,
        det_metrics: list[DecisionMetricEntry],
        tool_results: dict[str, Any],
        valid_source_ids: list[str],
        intent: QuestionIntent,
    ) -> dict[str, Any]:
        # Compact tool observations for 4096-token context
        def _compact_vobs(raw_obs: Any) -> Any:
            if not isinstance(raw_obs, dict):
                return str(raw_obs)[:360] if raw_obs else None
            scenes = []
            for sc in (raw_obs.get("visible_scenes") or [])[:3]:
                if isinstance(sc, dict):
                    txt = sc.get("on_screen_text") or []
                    txt_s = ";".join(str(t) for t in txt)[:160] if isinstance(txt, list) else str(txt)[:160]
                    scenes.append(f"{sc.get('reference','')}:{str(sc.get('description',''))[:110]}[{txt_s}]")
            return {
                "scenes": scenes,
                "lang": raw_obs.get("language_detected"),
                "fit": str(raw_obs.get("placement_and_audience_fit") or "")[:140],
            }

        compact_media = {
            aid: {
                "status": v.get("status"),
                "copy": (v.get("ad_copy") or "")[:180],
                "cta": v.get("cta"),
                "timestamps": [m.get("sampled_timestamps") for m in v.get("media_metadata", []) if m.get("sampled_timestamps")],
                "obs": _compact_vobs(v.get("visual_observation")),
            }
            for aid, v in tool_results.get("media_inspections", {}).items()
        }
        case_dids = {c_did for c in candidates for c_did in c.delivery_ids}
        all_comps = tool_results.get("completed_comparisons", [])
        relevant_comps = [
            c for c in all_comps if any(did in case_dids for a in c["arms"] for did in a["delivery_ids"])
        ]
        compact_comps = [
            {
                "comparison_id": c["comparison_id"],
                "multi_factor": c["likely_multi_factor"],
                "arms": [
                    {
                        "arm_id": a["arm_id"],
                        "delivery_ids": a["delivery_ids"],
                        "ad_ids": a["ad_ids"],
                        "languages": a["languages"],
                        "changed": a["changed_element"][:120],
                        "fixed": a["held_fixed"][:120],
                        "spend": a["spend_usd"],
                        "outcomes": a["qualifying_outcomes"],
                        "cpa": a["cpa_usd"],
                        "sec_rate": a["secondary_rate_pct"],
                        "sec_num": a["secondary_numerator"],
                        "sec_den": a["secondary_denominator"],
                        "meets_limit": a["meets_limit"],
                        "out_status": a["outcome_status"],
                        "sec_status": a["secondary_status"],
                    }
                    for a in c["arms"]
                ],
            }
            for c in relevant_comps[:2]
        ]
        case_refs = {
            request.case_id,
            request.campaign_id,
            brief.source_file,
            *[s.scope_id for s in scopes],
            *[c.ad_variant_id for c in candidates if c.delivery_ids or c.is_eligible_for_funding],
            *[did for c in candidates if c.scope_eligible for did in c.delivery_ids],
            *[oid for c in candidates for oid in c.outcome_report_ids],
            *[sid for c in candidates for sid in c.secondary_report_ids],
            *[c["comparison_id"] for c in compact_comps],
            *[c.active_limit_id for c in candidates if c.active_limit_id],
            *[c.future_limit_release.limit_id for c in candidates if c.future_limit_release],
        }
        compact_peers = None
        if intent.requires_peer_benchmark and tool_results.get("peer_benchmarks"):
            compact_peers = [
                {
                    "ad_id": p["ad_id"],
                    "brand": p["brand"],
                    "copy": (p.get("ad_copy") or "")[:90],
                    "cta": p.get("cta"),
                    "n_deliv": len(p.get("deliveries", [])),
                }
                for p in tool_results["peer_benchmarks"][:3]
            ]
        tools_compact: dict[str, Any] = {}
        if compact_comps:
            tools_compact["comparisons"] = compact_comps
        include_vsegs = bool(
            tool_results.get("video_segments")
            and (
                intent.requires_media_inspection
                or intent.requires_future_test_proposal
                or intent.requires_new_creative_brief
                or any(k in request.question.lower() for k in ("video", "segment", "opening", "timestamp", "playback", "scene", "clip", "second"))
            )
        )
        if include_vsegs:
            top_vsegs = sorted(tool_results["video_segments"], key=lambda x: -(x.get("cta_clicks") or 0))[:6]
            tools_compact["video_segments"] = [
                [s["segment_report_id"], s["delivery_id"], s["timestamp_range"], s["playbacks_at_start"], s["playbacks_at_end"], s["cta_clicks"], s["cta_clicks_per_100_playbacks"]]
                for s in top_vsegs
            ]
            for s in top_vsegs:
                case_refs.add(s["segment_report_id"])
        if compact_media:
            tools_compact["media"] = compact_media
        if compact_peers:
            tools_compact["peers"] = compact_peers
        if tool_results.get("extra_calculations"):
            tools_compact["calcs"] = tool_results["extra_calculations"]

        evidence_rows = []
        for c in candidates:
            if not (c.delivery_ids or c.is_eligible_for_funding or c.active_limit_id):
                continue
            p_str = f"{round(float(c.primary.value), 2)}" if c.primary.value is not None else c.primary.status.value
            s_str = (
                f"{round(float(c.secondary.value), 2)}%({c.secondary.numerator}/{c.secondary.denominator},meets={c.secondary.meets_limit})"
                if c.secondary.value is not None
                else c.secondary.status.value
            )
            refs_inline = [*c.outcome_report_ids, *c.secondary_report_ids, *c.delivery_ids[:2]]
            if c.active_limit_id:
                refs_inline.append(c.active_limit_id)
            cap_str = f" cap=${round(float(c.effective_cap_usd), 2)}" if c.effective_cap_usd is not None else ""
            evidence_rows.append(
                f"{c.ad_variant_id} in {c.scope_id}: elig={c.is_eligible_for_funding} spend=${round(float(c.spend_usd), 2)} "
                f"q={c.qualifying_outcomes} pri={p_str} sec={s_str}{cap_str} refs={refs_inline}"
            )

        return {
            "request": {
                "case_id": request.case_id,
                "question": request.question,
                "as_of": request.as_of.isoformat(),
                "deadline": request.decision_deadline.isoformat(),
                "budget_usd": float(request.budget_usd),
                "objective": request.objective.value,
                "secondary": f"{request.secondary_metric} {request.secondary_operator.value} {request.secondary_limit_pct}%",
            },
            "scopes": [
                [s.scope_id, s.region or s.country, s.audience, s.os, s.language, s.eligible, float(s.max_spend_usd) if s.max_spend_usd is not None else None]
                for s in scopes
            ],
            "evidence_rows": evidence_rows,
            "funded_allocations": solver_output.allocations,
            "unallocated_usd": float(solver_output.unallocated_budget_usd),
            "binding": solver_output.binding_constraints,
            "tools": tools_compact,
            "valid_source_ids": sorted(case_refs),
        }

    @staticmethod
    def _assemble_plan(
        *,
        request: MarketingRequest,
        locked_allocs: list[AllocationItem],
        solver_output: SolverOutput,
        det_metrics: list[DecisionMetricEntry],
        raw_synthesis: dict[str, Any],
        has_test_pricing: bool = False,
        test_feasibility: Optional[dict[str, Any]] = None,
        valid_ad_ids: Optional[set[str]] = None,
    ) -> CampaignPlan:
        if isinstance(raw_synthesis, list):
            raw_synthesis = raw_synthesis[0] if raw_synthesis and isinstance(raw_synthesis[0], dict) else {}
        if not isinstance(raw_synthesis, dict):
            raw_synthesis = {}

        dm_list = [m.model_copy(deep=True) for m in det_metrics]
        ad_set = valid_ad_ids or set()

        def _norm_src(s: Any) -> Optional[str]:
            if s is None:
                return None
            txt = str(s).strip()
            if not txt:
                return None
            if txt.startswith("media/"):
                tail = txt.split("/", 1)[1]
                if tail in ad_set:
                    return tail
            return txt

        recs: list[CreativeRecommendationEntry] = []
        for x in raw_synthesis.get("creative_recommendations_json") or []:
            if isinstance(x, dict):
                if "source_id" in x:
                    x = {**x, "source_id": _norm_src(x.get("source_id"))}
                try:
                    recs.append(CreativeRecommendationEntry.model_validate(x))
                except Exception:
                    continue

        comps: list[ComparisonEntry] = []
        for x in raw_synthesis.get("comparisons_json") or []:
            if isinstance(x, dict):
                x = dict(x)
                # Unwrap accidental single-key wrapper like {"analyzed": {...}} or {"proposed": {...}}
                if len(x) == 1 and isinstance(next(iter(x.values())), dict):
                    inner = next(iter(x.values()))
                    if any(k in inner for k in ("status", "arms", "decision_rule", "comparison_id")):
                        x = dict(inner)
                raw_cid = x.get("comparison_id")
                if isinstance(raw_cid, str) and raw_cid.strip().lower() in ("", "none", "null", "n/a"):
                    x["comparison_id"] = None
                if x.get("status") == "analyzed":
                    cid_str = str(x.get("comparison_id") or "").strip()
                    if not cid_str:
                        # Only promote to proposed when explicit decision rule/hypothesis exists (not fake analyzed findings)
                        if x.get("decision_rule") or x.get("rule") or x.get("hypothesis"):
                            x["status"] = "proposed"
                        else:
                            continue
                    elif not cid_str.startswith("ab-test_"):
                        # Drop hallucinated non-comparison IDs (e.g. outcome-report_*, ad-limit_*, ad_X_vs_ad_Y, tools.*)
                        continue
                if x.get("status") == "proposed":
                    x["comparison_id"] = None
                    if not isinstance(x.get("arms"), list) or not x["arms"]:
                        x["arms"] = [str(x["arms"])] if isinstance(x.get("arms"), str) and x["arms"] else ["control", "treatment"]
                    for list_key in ("varied", "held_fixed"):
                        val = x.get(list_key)
                        if isinstance(val, str):
                            x[list_key] = [val] if val else []
                        elif not isinstance(val, list):
                            x[list_key] = []
                        else:
                            x[list_key] = [str(item) for item in val]
                    dr = x.get("decision_rule")
                    if isinstance(dr, dict):
                        x["decision_rule"] = "; ".join(f"{k}={v}" for k, v in dr.items())
                    elif not dr:
                        fallback_rule = x.get("rule") or x.get("hypothesis") or x.get("finding")
                        if fallback_rule:
                            x["decision_rule"] = (
                                "; ".join(f"{k}={v}" for k, v in fallback_rule.items())
                                if isinstance(fallback_rule, dict)
                                else str(fallback_rule)
                            )
                    if test_feasibility is not None:
                        x["estimated_cost_usd"] = test_feasibility["estimated_cost_usd"]
                        x["available_for_test_usd"] = test_feasibility["available_for_test_usd"]
                        x["fits_budget"] = test_feasibility["fits_budget"]
                        if "fits_deadline" in test_feasibility:
                            x["fits_deadline"] = test_feasibility["fits_deadline"]
                    elif not has_test_pricing:
                        x = {
                            k: v
                            for k, v in x.items()
                            if k not in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")
                        }
                try:
                    comps.append(ComparisonEntry.model_validate(x))
                except Exception:
                    continue

        _internal_prompt_keys = {
            "request",
            "scopes",
            "evidence_rows",
            "funded_allocations",
            "unallocated_usd",
            "binding",
            "tools",
            "tools.calcs",
            "valid_source_ids",
            "calcs",
            "media",
            "media_hints",
            "video_segment_hints",
            "peers",
            "comparisons",
            "video_segments",
            "stress_tests",
            "uncertainty_notes",
            "test_feasibility",
            "booking_projections",
            "bounded_uncertainty",
            "required_analyzed_comp_ids",
            "requires_proposed_comp",
            "previous_output",
            "decision_metrics_json",
            "allocations_json",
            "unallocated_budget_usd",
            "inspect_copy",
            "inspect_media",
            "get_peer_benchmarks",
            "analyze_video_segments",
            "pool_deliveries",
            "compute_stress_test",
            "compute_forecast",
            "compute_test_feasibility",
        }
        refs: list[EvidenceRefEntry] = []
        for x in raw_synthesis.get("evidence_refs_json") or []:
            if isinstance(x, dict) and x.get("source_id") and x.get("detail"):
                ns = _norm_src(x["source_id"])
                if ns and ns not in _internal_prompt_keys:
                    refs.append(EvidenceRefEntry(source_id=ns, detail=str(x["detail"])))

        rationale = str(raw_synthesis.get("rationale") or "").strip()

        return CampaignPlan(
            case_id=request.case_id,
            allocations_json=locked_allocs,
            unallocated_budget_usd=solver_output.unallocated_budget_usd,
            decision_metrics_json=dm_list,
            creative_recommendations_json=recs,
            comparisons_json=comps,
            evidence_refs_json=refs,
            rationale=rationale,
        )

    @staticmethod
    def _build_offline_diagnostic_plan(
        request: MarketingRequest,
        brief: CampaignBrief,
        candidates: list[CandidateEvaluation],
        solver_output: SolverOutput,
        locked_allocs: list[AllocationItem],
        det_metrics: list[DecisionMetricEntry],
        valid_source_ids: set[str],
    ) -> CampaignPlan:
        refs = [EvidenceRefEntry(source_id=request.case_id, detail=f"Diagnostic offline run for {request.objective.value} (non-LLM mode).")]
        for c in candidates:
            if c.is_eligible_for_funding:
                for rid in c.outcome_report_ids[:1] + c.secondary_report_ids[:1]:
                    if rid in valid_source_ids:
                        refs.append(EvidenceRefEntry(source_id=rid, detail=f"Deterministic report for {c.ad_variant_id} in {c.scope_id}."))
        rationale = (
            f"[DIAGNOSTIC OFFLINE MODE - NOT LLM INFERENCE] Allocated ${request.budget_usd - solver_output.unallocated_budget_usd} "
            f"of ${request.budget_usd} across {len(locked_allocs)} eligible placement(s); unallocated ${solver_output.unallocated_budget_usd}."
        )
        return CampaignPlan(
            case_id=request.case_id,
            allocations_json=locked_allocs,
            unallocated_budget_usd=solver_output.unallocated_budget_usd,
            decision_metrics_json=det_metrics,
            creative_recommendations_json=[],
            comparisons_json=[],
            evidence_refs_json=refs,
            rationale=rationale,
        )
