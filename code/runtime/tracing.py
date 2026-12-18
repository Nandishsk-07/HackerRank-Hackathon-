"""Structured per-case JSONL runtime tracer and run manifest writer."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CaseTracer:
    """Thread-safe JSONL trace recorder for one case inside a run."""

    def __init__(self, trace_dir: Path, run_id: str, case_id: str) -> None:
        self.trace_dir = Path(trace_dir)
        self.run_id = run_id
        self.case_id = case_id
        self.cases_dir = self.trace_dir / run_id / "cases"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.cases_dir / f"{case_id}.jsonl"
        self._lock = threading.Lock()
        # Start fresh trace for this case run
        self.trace_file.write_text("", encoding="utf-8")

    def log_event(
        self,
        event_type: str,
        name: str,
        *,
        parent_event_id: Optional[str] = None,
        inputs: Any = None,
        outputs_summary: Any = None,
        source_ids: Optional[list[str]] = None,
        duration_ms: Optional[float] = None,
        usage: Optional[dict[str, Any]] = None,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> str:
        eid = uuid.uuid4().hex[:12]
        record = {
            "event_id": eid,
            "parent_event_id": parent_event_id,
            "run_id": self.run_id,
            "case_id": self.case_id,
            "timestamp": utc_now_iso(),
            "event_type": event_type,
            "name": name,
            "status": status,
        }
        if inputs is not None:
            record["inputs"] = inputs
        if outputs_summary is not None:
            record["outputs_summary"] = outputs_summary
        if source_ids is not None:
            record["source_ids"] = source_ids
        if duration_ms is not None:
            record["duration_ms"] = round(duration_ms, 2)
        if usage is not None:
            record["usage"] = usage
        if error is not None:
            record["error"] = error

        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            with self.trace_file.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)
        return eid


def write_run_manifest(
    trace_dir: Path,
    run_id: str,
    manifest_data: dict[str, Any],
) -> Path:
    run_dir = Path(trace_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mpath = run_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return mpath
