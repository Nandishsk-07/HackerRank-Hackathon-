"""Read-only Phase 1 discovery script for inspecting CSVs, briefs, and SQLite databases."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path


def inspect_csv(path: Path) -> dict:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    summary = {
        "file": path.name,
        "columns": fieldnames,
        "row_count": len(rows),
    }
    if "case_id" in fieldnames:
        case_ids = [r["case_id"] for r in rows]
        summary["unique_case_ids"] = len(set(case_ids))
    if "campaign_id" in fieldnames:
        summary["unique_campaigns"] = sorted({r["campaign_id"] for r in rows})
    if "objective" in fieldnames:
        summary["objectives"] = sorted({r["objective"] for r in rows})
    if "success_event" in fieldnames:
        summary["success_events"] = sorted({r["success_event"] for r in rows})
    if "secondary_metric" in fieldnames:
        summary["secondary_metrics"] = sorted({r["secondary_metric"] for r in rows})
    if "secondary_operator" in fieldnames:
        summary["secondary_operators"] = sorted({r["secondary_operator"] for r in rows})
    if rows:
        summary["sample_rows"] = rows[:2]
    return summary


def inspect_sqlite(path: Path) -> dict:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = [
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        table_info = {}
        for t in tables:
            cols = [dict(r) for r in conn.execute(f'PRAGMA table_info("{t}")').fetchall()]
            fks = [dict(r) for r in conn.execute(f'PRAGMA foreign_key_list("{t}")').fetchall()]
            cnt = conn.execute(f'SELECT COUNT(*) AS c FROM "{t}"').fetchone()["c"]
            sample = [dict(r) for r in conn.execute(f'SELECT * FROM "{t}" LIMIT 3').fetchall()]
            table_info[t] = {
                "row_count": cnt,
                "columns": cols,
                "foreign_keys": fks,
                "sample_rows": sample,
            }
        return {"file": path.name, "tables": table_info}
    finally:
        conn.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    dataset_dir = repo_root / "dataset"

    print("=== CSV FILES ===")
    for csv_name in [
        "marketing_requests.csv",
        "sample_marketing_requests.csv",
        "sample_output.csv",
        "output.csv",
    ]:
        p = dataset_dir / csv_name
        if p.exists():
            info = inspect_csv(p)
            # Do not print sample_output rows to keep discovery clean of reference answers; just structure
            if csv_name == "sample_output.csv":
                info["sample_rows"] = f"<omitted {info['row_count']} worked sample rows>"
            print(json.dumps(info, indent=2))

    print("\n=== SQLITE DATABASES ===")
    for db_path in sorted(dataset_dir.glob("*.sqlite")):
        print(json.dumps(inspect_sqlite(db_path), indent=2, default=str))


if __name__ == "__main__":
    main()
