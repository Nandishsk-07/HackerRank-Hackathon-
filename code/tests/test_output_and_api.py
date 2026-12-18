"""End-to-end API, CSV serialization, and official sample dataset baseline checks."""

from __future__ import annotations

import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import Settings
from evaluation.evaluator import evaluate_predictions
from main import solve
from models import CampaignPlan
from runtime.writer import OUTPUT_COLUMNS, write_csv_atomic
from tools.repository import ReadOnlyRepository


def test_atomic_csv_writer_and_nan_rejection(tmp_path: Path) -> None:
    p1 = CampaignPlan(
        case_id="c1",
        allocations_json=[],
        unallocated_budget_usd=Decimal("100"),
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[],
        rationale="No eligible placement.",
    )
    out_csv = tmp_path / "out.csv"
    write_csv_atomic([p1], out_csv, ["c1"])
    raw = out_csv.read_bytes()
    assert b"\r\n" not in raw
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == OUTPUT_COLUMNS
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["case_id"] == "c1"
        assert rows[0]["unallocated_budget_usd"] == "100"
        assert json.loads(rows[0]["allocations_json"]) == []

    # NaN rejected
    with pytest.raises(ValueError):
        CampaignPlan(
            case_id="c2",
            unallocated_budget_usd=Decimal("NaN"),
            rationale="bad",
        ).to_csv_dict()


def test_solve_api_diagnostic_offline_single_case(tmp_path: Path) -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    req = repo.get_request("case_01", mode="sample")
    settings = Settings.from_env(
        dataset_dir=DATASET_DIR,
        run_id="test_diag",
        diagnostic_offline=True,
    )
    object.__setattr__(settings, "trace_dir", tmp_path / "traces")
    plan = solve(req, settings=settings, repo=repo)
    assert plan.case_id == "case_01"
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in plan.allocations_json}
    assert alloc_map == {("ad_13", "scope_29"): 110, ("ad_12", "scope_110"): 55}
    assert plan.unallocated_budget_usd == Decimal("15")


def test_official_sample_output_passes_independent_evaluator() -> None:
    res = evaluate_predictions(
        dataset_dir=DATASET_DIR,
        predictions_csv=DATASET_DIR / "sample_output.csv",
        mode="sample",
    )
    assert res["structural_errors"] == []
    assert res["fail_count"] == 0, f"Unexpected failures on sample_output.csv: {[v for v in res['verdicts'] if v.verdict != 'PASS']}"
    assert res["pass_count"] == 37
