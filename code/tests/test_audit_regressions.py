"""Generalized regression & mutation tests for Priorities 1-5."""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = CODE_DIR.parent / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.model_adapter import ModelAdapter
from agent.orchestrator import CampaignOrchestrator
from agent.validator import validate_plan_hard
from config import Settings
from evaluation.evaluator import IndependentDataChecker
from models import ComparisonEntry, CreativeRecommendationEntry
from tools.metrics import (
    check_copy_language_match,
    extract_bounded_uncertainty_spec,
    extract_question_test_pricing,
)
from tools.repository import ReadOnlyRepository


def _offline_orch() -> tuple[ReadOnlyRepository, CampaignOrchestrator]:
    repo = ReadOnlyRepository(DATASET_DIR)
    cfg = Settings(dataset_dir=DATASET_DIR, diagnostic_offline=True, llm_provider="ollama", max_cost_usd=0.0)
    return repo, CampaignOrchestrator(repo, cfg, ModelAdapter(cfg))


def test_priority1_indivisible_bookings_max_outcomes() -> None:
    repo, orch = _offline_orch()
    p54 = orch.solve(repo.get_request("case_54", mode="full"))
    assert len(p54.allocations_json) == 1
    assert p54.allocations_json[0].ad_variant_id == "ad_41"
    assert p54.allocations_json[0].allocation_usd == 150
    assert p54.unallocated_budget_usd == Decimal("10")

    p197 = orch.solve(repo.get_request("case_197", mode="full"))
    assert len(p197.allocations_json) == 1
    assert p197.allocations_json[0].ad_variant_id == "ad_76"
    assert p197.allocations_json[0].allocation_usd == 142
    assert p197.unallocated_budget_usd == Decimal("13")

    # Evaluator catches partial split violation
    checker = IndependentDataChecker(DATASET_DIR)
    req54 = next(r for r in checker.load_requests("full") if r["case_id"] == "case_54")
    bad_row = p54.to_csv_dict()
    bad_row["allocations_json"] = json.dumps([
        {"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_336"}, "allocation_usd": 89},
        {"ad_variant_id": "ad_42", "scope": {"scope_id": "scope_336"}, "allocation_usd": 71},
    ])
    bad_row["unallocated_budget_usd"] = "0"
    v = checker.evaluate_case(req54, bad_row)
    assert v.verdict == "FAIL"
    assert "CAP_BUDGET" in v.categories


def test_priority2_net_value_active_signed_terms_vs_abstain() -> None:
    repo, orch = _offline_orch()
    for cid, exp_ad, exp_amt in [("case_59", "ad_101", 135), ("case_343", "ad_82", 160), ("case_626", "ad_81", 160)]:
        plan = orch.solve(repo.get_request(cid, mode="full"))
        assert len(plan.allocations_json) == 1
        assert plan.allocations_json[0].ad_variant_id == exp_ad
        assert plan.allocations_json[0].allocation_usd == exp_amt
        assert plan.unallocated_budget_usd == Decimal("0")

    # Negative net value block must abstain cleanly
    p470 = orch.solve(repo.get_request("case_470", mode="full"))
    assert p470.allocations_json == []
    assert p470.unallocated_budget_usd == Decimal("135")

    # Evaluator catches false abstention on case_59
    checker = IndependentDataChecker(DATASET_DIR)
    req59 = next(r for r in checker.load_requests("full") if r["case_id"] == "case_59")
    bad59 = orch.solve(repo.get_request("case_59", mode="full")).to_csv_dict()
    bad59["allocations_json"] = "[]"
    bad59["unallocated_budget_usd"] = "135"
    v = checker.evaluate_case(req59, bad59)
    assert v.verdict == "FAIL"
    assert "CAP_BUDGET" in v.categories


def test_priority3_experiment_economics_two_arms_plus_fees() -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    r91 = repo.get_request("case_91", mode="full")
    tp91 = extract_question_test_pricing(r91.question)
    assert tp91["arm_costs_usd"] == [24.0, 24.0]
    assert tp91["one_time_fees_usd"] == 0.0

    r121 = repo.get_request("case_121", mode="full")
    tp121 = extract_question_test_pricing(r121.question)
    assert tp121["arm_costs_usd"] == [27.0, 27.0]
    assert tp121["one_time_fees_usd"] == 6.0

    checker = IndependentDataChecker(DATASET_DIR)
    req91_d = next(r for r in checker.load_requests("full") if r["case_id"] == "case_91")
    _, orch = _offline_orch()
    row91 = orch.solve(r91).to_csv_dict()
    row91["comparisons_json"] = json.dumps([{
        "status": "proposed", "comparison_id": None, "arms": ["c", "t"],
        "varied": ["prompt"], "held_fixed": ["scope"],
        "estimated_cost_usd": 24, "available_for_test_usd": 27, "fits_budget": True,
        "decision_rule": "Switch if cheaper.",
    }])
    v91 = checker.evaluate_case(req91_d, row91)
    assert v91.verdict == "FAIL"
    assert "COMPARISON" in v91.categories


def test_priority4_bounded_uncertainty_and_copy_language() -> None:
    assert check_copy_language_match("Prueba el proceso de Payment Link", "es-US") is True
    assert check_copy_language_match("Try the Payment Link workflow", "es-US") is False

    repo, orch = _offline_orch()
    p642 = orch.solve(repo.get_request("case_642", mode="full"))
    assert len(p642.allocations_json) == 1
    assert p642.allocations_json[0].ad_variant_id == "ad_191"
    assert p642.allocations_json[0].allocation_usd == 140
    # Secondary observation must stay pending (not invented as confirmed)
    dm_191 = next(m for m in p642.decision_metrics_json if m.ad_variant_id == "ad_191")
    assert dm_191.secondary.status == "pending"
    assert dm_191.secondary.meets_limit is None

    p643 = orch.solve(repo.get_request("case_643", mode="full"))
    assert p643.allocations_json == []
    assert p643.unallocated_budget_usd == Decimal("140")

    # Evaluator catches English ad funded in Spanish scope
    checker = IndependentDataChecker(DATASET_DIR)
    req642_d = next(r for r in checker.load_requests("full") if r["case_id"] == "case_642")
    bad642 = p642.to_csv_dict()
    bad642["allocations_json"] = json.dumps([
        {"ad_variant_id": "ad_107", "scope": {"scope_id": "scope_1462"}, "allocation_usd": 140}
    ])
    v = checker.evaluate_case(req642_d, bad642)
    assert v.verdict == "FAIL"
    assert "ELIGIBILITY" in v.categories


def test_priority5_scoped_comparisons_creatives_and_rationale() -> None:
    repo, orch = _offline_orch()
    checker = IndependentDataChecker(DATASET_DIR)

    # Reject out-of-case ab-test_550 on case_36
    r36 = repo.get_request("case_36", mode="full")
    row36 = orch.solve(r36).to_csv_dict()
    row36["comparisons_json"] = json.dumps([{
        "status": "analyzed", "comparison_id": "ab-test_550", "arms": ["arm_01", "arm_02"],
        "varied": ["opening"], "held_fixed": ["copy"], "finding": "out of scope test",
    }])
    req36_d = next(r for r in checker.load_requests("full") if r["case_id"] == "case_36")
    v36 = checker.evaluate_case(req36_d, row36)
    assert v36.verdict == "FAIL"
    assert "COMPARISON" in v36.categories

    # Reject missing case-scoped ab-test_80 and creative rec on case_80
    r80 = repo.get_request("case_80", mode="full")
    row80 = orch.solve(r80).to_csv_dict()
    req80_d = next(r for r in checker.load_requests("full") if r["case_id"] == "case_80")
    v80 = checker.evaluate_case(req80_d, row80)
    assert v80.verdict == "FAIL"
    assert "COMPARISON" in v80.categories
    assert "CREATIVE" in v80.categories

    # Reject rationale contradiction claiming no budget remains when unallocated > 0
    row91 = orch.solve(repo.get_request("case_91", mode="full")).to_csv_dict()
    row91["rationale"] = "All budget is exhausted with $0 unallocated remaining."
    req91_d = next(r for r in checker.load_requests("full") if r["case_id"] == "case_91")
    v91 = checker.evaluate_case(req91_d, row91)
    assert v91.verdict == "FAIL"
    assert "SCHEMA" in v91.categories


def test_assemble_plan_unwraps_wrapped_proposed_and_dict_rule() -> None:
    repo, orch = _offline_orch()
    r122 = repo.get_request("case_122", mode="full")
    base = orch.solve(r122)
    raw = {
        "rationale": "Funded rollout leaves $37 unallocated; test needs $54.",
        "evidence_refs_json": [
            {"source_id": "test_feasibility", "detail": "wrapper"},
            {"source_id": "case_122", "detail": "Case rule requires $27 per arm."},
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [
            {"analyzed": {"status": "proposed", "comparison_id": None, "decision_rule": {"primary": "lower CPA"}}}
        ],
    }
    plan = CampaignOrchestrator._assemble_plan(
        request=r122,
        locked_allocs=base.allocations_json,
        solver_output=type("S", (), {"unallocated_budget_usd": base.unallocated_budget_usd})(),
        det_metrics=base.decision_metrics_json,
        raw_synthesis=raw,
        has_test_pricing=True,
        test_feasibility={"estimated_cost_usd": 54.0, "available_for_test_usd": 37.0, "fits_budget": False},
        valid_ad_ids={"ad_101", "ad_102"},
    )
    assert len(plan.comparisons_json) == 1
    assert plan.comparisons_json[0].status == "proposed"
    assert plan.comparisons_json[0].estimated_cost_usd == 54.0
    assert plan.comparisons_json[0].fits_budget is False
    assert [e.source_id for e in plan.evidence_refs_json] == ["case_122"]


def test_model_adapter_merges_multi_dict_list(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(llm_provider="ollama", llm_model="qwen3.5:4b", max_cost_usd=0.0, max_retries=0)
    ad = ModelAdapter(cfg)
    monkeypatch.setattr(ad, "_provider_available", lambda p, m=None: p == "ollama")
    monkeypatch.setattr(
        ad,
        "_call_ollama_text",
        lambda *a, **kw: (
            '[{"rationale":"ok"},{"evidence_refs_json":[]},{"creative_recommendations_json":[]},{"comparisons_json":[]}]',
            50, 20, 70, None,
        ),
    )
    out = ad.generate_json(system_prompt="s", user_prompt="u", case_id="c_merge", phase="synthesis")
    assert out["parsed"]["rationale"] == "ok"
    assert out["parsed"]["comparisons_json"] == []
