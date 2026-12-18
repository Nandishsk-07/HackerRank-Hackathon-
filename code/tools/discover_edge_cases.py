"""Check edge cases in SQLite tables: missing media, tie dates, partial windows, remaining_capacity, peer scopes."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path


def query_db(ds: Path, db: str, sql: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{(ds / db).resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql).fetchall()]
    finally:
        conn.close()


def main() -> None:
    ds = Path(__file__).resolve().parents[2] / "dataset"

    # 1. Missing media
    media_rows = query_db(ds, "ads.sqlite", "SELECT ad_id, campaign_id, ad_source, media_path FROM ads WHERE media_path != '' AND media_path IS NOT NULL")
    missing = [r for r in media_rows if not (ds / r["media_path"]).exists()]
    print("Missing media rows:", missing)

    # 2. Ties on reported_on
    print("outcome ties on (delivery_id, event, reported_on):",
          query_db(ds, "outcome_reports.sqlite", "SELECT delivery_id, event, reported_on, COUNT(*) c FROM outcome_reports GROUP BY delivery_id, event, reported_on HAVING c > 1"))
    print("secondary ties on (delivery_id, metric, reported_on):",
          query_db(ds, "secondary_reports.sqlite", "SELECT delivery_id, metric, reported_on, COUNT(*) c FROM secondary_reports GROUP BY delivery_id, metric, reported_on HAVING c > 1"))
    print("ad_limits ties on (scope_id, ad_id, effective_on, reported_on):",
          query_db(ds, "ad_limits.sqlite", "SELECT scope_id, ad_id, effective_on, reported_on, COUNT(*) c FROM ad_limits GROUP BY scope_id, ad_id, effective_on, reported_on HAVING c > 1"))

    # 3. Distinct measurement_definition patterns
    mdefs = query_db(ds, "outcome_reports.sqlite", "SELECT DISTINCT measurement_definition FROM outcome_reports WHERE measurement_definition IS NOT NULL")
    print(f"Distinct measurement_definition count: {len(mdefs)}")
    for m in mdefs[:20]:
        print("  mdef:", m["measurement_definition"])

    # 4. Null case_id scopes -> deliveries
    null_scopes = query_db(ds, "case_scopes.sqlite", "SELECT scope_id FROM case_scopes WHERE case_id IS NULL")
    null_ids = [r["scope_id"] for r in null_scopes]
    placeholders = ",".join("?" for _ in null_ids)
    conn = sqlite3.connect(f"file:{(ds / 'delivery_report.sqlite').resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    delivs = [dict(r) for r in conn.execute(f"SELECT DISTINCT ad_id FROM delivery_report WHERE scope_id IN ({placeholders})", null_ids).fetchall()]
    conn.close()
    peer_ads = query_db(ds, "ads.sqlite", "SELECT ad_id, ad_source, campaign_id FROM ads WHERE ad_source='peer'")
    print("Ads in null case_id scopes:", len(delivs), "peer ads in catalog:", len(peer_ads))
    print("Are all null-scope ads peer?", set(r["ad_id"] for r in delivs) <= set(r["ad_id"] for r in peer_ads))

    # 5. ad_limits remaining_capacity examples
    rem = query_db(ds, "ad_limits.sqlite", "SELECT * FROM ad_limits WHERE remaining_capacity IS NOT NULL LIMIT 10")
    print("ad_limits with remaining_capacity:")
    for r in rem:
        print(" ", r)

    # 6. Check net_value requests without outcome_value_usd
    with (ds / "marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    nv_no_val = [r for r in rows if r["objective"] == "net_value" and r["outcome_value_usd"] == ""]
    print(f"net_value without outcome_value_usd: {len(nv_no_val)}")
    for r in nv_no_val[:5]:
        print(" ", r["case_id"], r["campaign_id"], r["question"])

    # 7. Check incentive_cost_usd examples
    inc_rows = [r for r in rows if r["incentive_cost_usd"] != ""]
    print(f"rows with incentive_cost_usd: {len(inc_rows)}")
    for r in inc_rows[:3]:
        print(" ", r["case_id"], r["outcome_value_usd"], r["incentive_cost_usd"], r["question"][:180])


if __name__ == "__main__":
    main()
