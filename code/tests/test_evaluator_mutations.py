"""Mutation tests proving independent evaluator catches injected violations (Gate 6)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.evaluator import IndependentDataChecker


def _load_sample_case_01() -> tuple[dict[str, str], dict[str, str]]:
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        req = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        pred = next(r for r in csv.DictReader(f) if r["case_id"] == "case_01")
    return req, dict(pred)


def test_clean_sample_case_passes_independent_evaluator() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "PASS", f"Unexpected failure: {v.reasons}"


def test_mutation_catches_fake_source_id() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    refs = json.loads(pred["evidence_refs_json"])
    refs.append({"source_id": "outcome-report_999999", "detail": "fabricated"})
    pred["evidence_refs_json"] = json.dumps(refs)
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "FAIL"
    assert "EVIDENCE_PROVENANCE" in v.categories


def test_mutation_catches_future_cutoff_leak() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    # secondary-report_05 is delivery_04 reported on 2026-06-08 (> case_01 as_of 2026-06-05)
    refs = json.loads(pred["evidence_refs_json"])
    refs.append({"source_id": "secondary-report_05", "detail": "future leak"})
    pred["evidence_refs_json"] = json.dumps(refs)
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "FAIL"
    assert "TEMPORAL_CUTOFF" in v.categories


def test_mutation_catches_pending_funded_and_guardrail_breach() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    # Fund ad_13 in scope_110 (fails 12% > 10% uninstall limit)
    pred["allocations_json"] = json.dumps([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 50}])
    pred["unallocated_budget_usd"] = "130"
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "FAIL"
    assert "GUARDRAIL" in v.categories


def test_mutation_catches_cap_exceeded_and_bad_unallocated() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    # Exceed scope_29 $110 cap
    pred["allocations_json"] = json.dumps([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 120}])
    pred["unallocated_budget_usd"] = "50"  # wrong residual too
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "FAIL"
    assert "CAP_BUDGET" in v.categories


def test_mutation_catches_peer_ad_funded() -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    pred["allocations_json"] = json.dumps([{"ad_variant_id": "ad_14", "scope": {"scope_id": "scope_29"}, "allocation_usd": 50}])
    pred["unallocated_budget_usd"] = "130"
    v = checker.evaluate_case(req, pred)
    assert v.verdict == "FAIL"
    assert "ELIGIBILITY" in v.categories


def test_mutation_catches_offline_trace_when_live_required(tmp_path: Path) -> None:
    checker = IndependentDataChecker(DATASET_DIR)
    req, pred = _load_sample_case_01()
    trace_file = tmp_path / "case_01.jsonl"
    trace_file.write_text('{"event_type":"tool_call","name":"retrieve"}\n', encoding="utf-8")
    v = checker.evaluate_case(req, pred, trace_path=trace_file, require_live_model_trace=True)
    assert v.verdict == "FAIL"
    assert "TRACE" in v.categories
