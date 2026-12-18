"""Checkpoint manager and atomic UTF-8 LF CSV writer for CampaignIQ."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable

from models import CampaignPlan

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_csv_atomic(plans: Iterable[CampaignPlan], output_path: Path, expected_case_ids: list[str]) -> None:
    """Validate coverage/order/schema and atomically write output.csv with UTF-8 + LF."""
    plan_map = {p.case_id: p for p in plans}
    if len(plan_map) != len(expected_case_ids):
        missing = [cid for cid in expected_case_ids if cid not in plan_map]
        extra = [cid for cid in plan_map if cid not in set(expected_case_ids)]
        raise ValueError(f"Output coverage mismatch: missing={missing[:5]}, extra={extra[:5]}")
    if set(plan_map.keys()) != set(expected_case_ids):
        raise ValueError("Output case_id set does not match input request case_ids.")

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_out_", suffix=".csv", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
            writer.writeheader()
            for cid in expected_case_ids:
                row = plan_map[cid].to_csv_dict()
                # Verify each JSON cell parses cleanly back to a list
                for jcol in OUTPUT_COLUMNS[1:2] + OUTPUT_COLUMNS[3:7]:
                    parsed = json.loads(row[jcol])
                    if not isinstance(parsed, list):
                        raise ValueError(f"{cid}.{jcol} did not serialize as JSON array.")
                writer.writerow(row)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class CheckpointStore:
    """Per-case checkpoint store keyed by run_id and config/code/input fingerprint."""

    def __init__(self, cache_dir: Path, run_id: str, fingerprint: str) -> None:
        self.base_dir = Path(cache_dir) / "checkpoints" / run_id
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self.meta_path = self.base_dir / "fingerprint.txt"
        if self.meta_path.exists():
            old_fp = self.meta_path.read_text(encoding="utf-8").strip()
            if old_fp != fingerprint:
                # Incompatible config/prompt/model/input; clear stale checkpoints for this run_id
                for p in self.base_dir.glob("*.json"):
                    p.unlink(missing_ok=True)
        self.meta_path.write_text(fingerprint, encoding="utf-8", newline="\n")

    def get(self, case_id: str) -> CampaignPlan | None:
        p = self.base_dir / f"{case_id}.json"
        if not p.exists():
            return None
        return CampaignPlan.model_validate_json(p.read_text(encoding="utf-8"))

    def put(self, plan: CampaignPlan) -> None:
        p = self.base_dir / f"{plan.case_id}.json"
        p.write_text(plan.model_dump_json(indent=2), encoding="utf-8", newline="\n")
