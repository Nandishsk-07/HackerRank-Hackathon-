"""Deep read-only inspection of SQLite snapshot semantics, joins, nulls, and request fields."""

from __future__ import annotations

import csv
import json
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

    print("ad_sources:", query_db(ds, "ads.sqlite", "SELECT ad_source, COUNT(*) c FROM ads GROUP BY ad_source"))
    print("empty media_path:", query_db(ds, "ads.sqlite", "SELECT COUNT(*) c FROM ads WHERE media_path='' OR media_path IS NULL"))

    # Check if all media_path files exist
    media_rows = query_db(ds, "ads.sqlite", "SELECT ad_id, media_path FROM ads WHERE media_path != '' AND media_path IS NOT NULL")
    missing_media = [r for r in media_rows if not (ds / r["media_path"]).exists()]
    print("media_rows:", len(media_rows), "missing_media:", len(missing_media))

    print("case_scopes null case_id:", query_db(ds, "case_scopes.sqlite", "SELECT COUNT(*) c FROM case_scopes WHERE case_id IS NULL"))
    print("case_scopes eligible vals:", query_db(ds, "case_scopes.sqlite", "SELECT eligible, COUNT(*) c FROM case_scopes GROUP BY eligible"))
    print("case_scopes null max_spend when eligible=1:", query_db(ds, "case_scopes.sqlite", "SELECT COUNT(*) c FROM case_scopes WHERE eligible=1 AND max_spend_usd IS NULL"))

    print("outcome stages:", query_db(ds, "outcome_reports.sqlite", "SELECT stage, COUNT(*) c FROM outcome_reports GROUP BY stage"))
    print("outcome null count:", query_db(ds, "outcome_reports.sqlite", "SELECT COUNT(*) c, COUNT(settles_on) s FROM outcome_reports WHERE count IS NULL"))
    print("outcome settles_on nonnull with count nonnull:", query_db(ds, "outcome_reports.sqlite", "SELECT COUNT(*) c FROM outcome_reports WHERE count IS NOT NULL AND settles_on IS NOT NULL"))
    print("outcome multi-snapshots:", query_db(ds, "outcome_reports.sqlite", "SELECT delivery_id, event, COUNT(*) c FROM outcome_reports GROUP BY delivery_id, event HAVING c > 1 LIMIT 5"))
    print("outcome multi examples:", query_db(ds, "outcome_reports.sqlite", """
        SELECT * FROM outcome_reports
        WHERE (delivery_id, event) IN (
            SELECT delivery_id, event FROM outcome_reports GROUP BY delivery_id, event HAVING COUNT(*) > 1 LIMIT 3
        )
        ORDER BY delivery_id, event, reported_on
    """))

    print("secondary null num/den:", query_db(ds, "secondary_reports.sqlite", "SELECT COUNT(*) c, COUNT(settles_on) s FROM secondary_reports WHERE numerator IS NULL OR denominator IS NULL"))
    print("secondary settles_on nonnull with num nonnull:", query_db(ds, "secondary_reports.sqlite", "SELECT COUNT(*) c FROM secondary_reports WHERE numerator IS NOT NULL AND settles_on IS NOT NULL"))
    print("secondary zero den:", query_db(ds, "secondary_reports.sqlite", "SELECT COUNT(*) c FROM secondary_reports WHERE denominator = 0"))
    print("secondary multi-snapshots:", query_db(ds, "secondary_reports.sqlite", "SELECT delivery_id, metric, COUNT(*) c FROM secondary_reports GROUP BY delivery_id, metric HAVING c > 1 LIMIT 5"))
    print("secondary multi examples:", query_db(ds, "secondary_reports.sqlite", """
        SELECT * FROM secondary_reports
        WHERE (delivery_id, metric) IN (
            SELECT delivery_id, metric FROM secondary_reports GROUP BY delivery_id, metric HAVING COUNT(*) > 1 LIMIT 3
        )
        ORDER BY delivery_id, metric, reported_on
    """))

    print("ad_limits multi:", query_db(ds, "ad_limits.sqlite", "SELECT scope_id, ad_id, COUNT(*) c FROM ad_limits GROUP BY scope_id, ad_id HAVING c > 1 LIMIT 5"))
    print("ad_limits multi examples:", query_db(ds, "ad_limits.sqlite", """
        SELECT * FROM ad_limits
        WHERE (scope_id, ad_id) IN (
            SELECT scope_id, ad_id FROM ad_limits GROUP BY scope_id, ad_id HAVING COUNT(*) > 1 LIMIT 3
        )
        ORDER BY scope_id, ad_id, effective_on, reported_on
    """))

    print("ab_tests summary:", query_db(ds, "ab_tests.sqlite", "SELECT COUNT(DISTINCT comparison_id) comps, COUNT(*) rows FROM ab_tests"))
    print("ab_tests arms per comp:", query_db(ds, "ab_tests.sqlite", "SELECT c, COUNT(*) n FROM (SELECT comparison_id, COUNT(DISTINCT arm_id) c FROM ab_tests GROUP BY comparison_id) GROUP BY c"))
    print("ab_tests multi-delivery arm:", query_db(ds, "ab_tests.sqlite", "SELECT comparison_id, arm_id, COUNT(*) c FROM ab_tests GROUP BY comparison_id, arm_id HAVING c > 1 LIMIT 5"))

    # Inspect CSV field distributions
    with (ds / "marketing_requests.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_obj = {}
    for r in rows:
        obj = r["objective"]
        by_obj.setdefault(obj, []).append(r)
    for obj, items in by_obj.items():
        nonempty_val = sum(1 for x in items if x["outcome_value_usd"] != "")
        nonempty_inc = sum(1 for x in items if x["incentive_cost_usd"] != "")
        print(f"objective={obj}: count={len(items)}, outcome_value_nonempty={nonempty_val}, incentive_nonempty={nonempty_inc}")
        if nonempty_val:
            print("  example with outcome_value_usd:", {k: items[0][k] for k in ["case_id", "objective", "outcome_value_usd", "incentive_cost_usd"]})
            for x in items:
                if x["outcome_value_usd"] != "":
                    print("  first nonempty:", {k: x[k] for k in ["case_id", "campaign_id", "budget_usd", "outcome_value_usd", "incentive_cost_usd", "question"]})
                    break


if __name__ == "__main__":
    main()
