"""Read-only SQLite, CSV, brief, and safe media repository layer."""

from __future__ import annotations

import csv
import re
import sqlite3
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Optional

from models import (
    AbTestArmRow,
    AdCreative,
    AdLimit,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    ObjectiveType,
    OutcomeReport,
    SecondaryOperator,
    SecondaryReport,
    VideoSegmentMetric,
)

ALLOWED_DBS = {
    "ab_tests.sqlite",
    "ad_limits.sqlite",
    "ads.sqlite",
    "case_scopes.sqlite",
    "delivery_report.sqlite",
    "outcome_reports.sqlite",
    "secondary_reports.sqlite",
    "video_segment_metrics.sqlite",
}


def _parse_date(val: Optional[str]) -> Optional[date]:
    if val is None or val == "":
        return None
    return date.fromisoformat(val.strip())


def _parse_decimal(val: Optional[str | float | int]) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    return Decimal(str(val).strip())


class ReadOnlyRepository:
    """Thread-safe read-only access layer enforcing dataset isolation and as_of cutoffs."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.dataset_dir}")
        self._brief_cache: dict[str, CampaignBrief] = {}
        self._load_briefs()

    def _connect(self, db_name: str) -> sqlite3.Connection:
        if db_name not in ALLOWED_DBS:
            raise ValueError(f"Disallowed SQLite database: {db_name}")
        db_path = (self.dataset_dir / db_name).resolve()
        if db_path.parent != self.dataset_dir or not db_path.exists():
            raise FileNotFoundError(f"Database not found under dataset: {db_name}")
        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _load_briefs(self) -> None:
        briefs_dir = (self.dataset_dir / "campaign_briefs").resolve()
        if not briefs_dir.exists():
            return
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
            if not m:
                continue
            cid = m.group(1).strip()
            title = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else cid
            about = self._extract_section(text, "What the campaign is about")
            prim = self._extract_bullet(text, "Primary metric")
            qual = self._extract_bullet(text, "Qualifying outcome")
            tot_b = self._extract_usd_bullet(text, "Total budget")
            test_b = self._extract_usd_bullet(text, "Testing allowance")
            ddl = self._extract_bullet(text, "Decision deadline")
            self._brief_cache[cid] = CampaignBrief(
                campaign_id=cid,
                title=title,
                about=about,
                primary_metric_text=prim,
                qualifying_outcome_text=qual,
                total_budget_usd=tot_b,
                testing_allowance_usd=test_b,
                decision_deadline_text=ddl,
                raw_text=text,
                source_file=f"campaign_briefs/{md_path.name}",
            )

    @staticmethod
    def _extract_section(text: str, heading: str) -> str:
        pat = rf"##\s+{re.escape(heading)}\s*\n+(.*?)(?=\n##\s+|\Z)"
        m = re.search(pat, text, flags=re.S)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_bullet(text: str, label: str) -> str:
        pat = rf"-\s+\*\*{re.escape(label)}\*\*\s*(.+)"
        m = re.search(pat, text)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_usd_bullet(text: str, label: str) -> Optional[Decimal]:
        line = ReadOnlyRepository._extract_bullet(text, label)
        m = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", line)
        return Decimal(m.group(1)) if m else None

    def resolve_media_paths(self, media_path_field: str) -> list[Path]:
        """Safely resolve single or multi-line media paths strictly within dataset/media."""
        if not media_path_field or not media_path_field.strip():
            return []
        media_root = (self.dataset_dir / "media").resolve()
        resolved: list[Path] = []
        for raw_line in media_path_field.splitlines():
            rel = raw_line.strip()
            if not rel:
                continue
            candidate = (self.dataset_dir / rel).resolve()
            try:
                candidate.relative_to(media_root)
            except ValueError as exc:
                raise ValueError(f"Path traversal rejected for media path: {rel}") from exc
            if not candidate.exists():
                raise FileNotFoundError(f"Referenced media asset does not exist: {rel}")
            resolved.append(candidate)
        return resolved

    # --- Request Ingestion ---

    def load_requests(self, mode: str = "full") -> list[MarketingRequest]:
        if mode == "full":
            csv_path = self.dataset_dir / "marketing_requests.csv"
        elif mode == "sample":
            csv_path = self.dataset_dir / "sample_marketing_requests.csv"
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            requests: list[MarketingRequest] = []
            seen: set[str] = set()
            for row in reader:
                cid = row["case_id"].strip()
                if cid in seen:
                    raise ValueError(f"Duplicate case_id in {csv_path.name}: {cid}")
                seen.add(cid)
                requests.append(
                    MarketingRequest(
                        case_id=cid,
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=date.fromisoformat(row["as_of"].strip()),
                        decision_deadline=date.fromisoformat(row["decision_deadline"].strip()),
                        budget_usd=Decimal(row["budget_usd"].strip()),
                        objective=ObjectiveType(row["objective"].strip()),
                        success_event=row["success_event"].strip(),
                        outcome_value_usd=_parse_decimal(row.get("outcome_value_usd")),
                        incentive_cost_usd=_parse_decimal(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=SecondaryOperator(row["secondary_operator"].strip()),
                        secondary_limit_pct=Decimal(row["secondary_limit_pct"].strip()),
                    )
                )
        return requests

    def get_request(self, case_id: str, mode: str = "full") -> MarketingRequest:
        for req in self.load_requests(mode=mode):
            if req.case_id == case_id:
                return req
        raise KeyError(f"case_id '{case_id}' not found in mode='{mode}'")

    # --- Brief & Catalog ---

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        if campaign_id not in self._brief_cache:
            raise KeyError(f"Campaign brief not found for {campaign_id}")
        return self._brief_cache[campaign_id]

    def get_ad_catalog(self, campaign_id: str, include_peers: bool = True) -> list[AdCreative]:
        with self._connect("ads.sqlite") as conn:
            if include_peers:
                rows = conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? OR ad_source = 'peer' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
        out: list[AdCreative] = []
        for r in rows:
            mp = r["media_path"] or ""
            paths = [line.strip() for line in mp.splitlines() if line.strip()]
            out.append(
                AdCreative(
                    ad_id=r["ad_id"],
                    campaign_id=r["campaign_id"],
                    ad_copy=r["ad_copy"],
                    cta=r["cta"],
                    media_path=mp,
                    media_paths=paths,
                    ad_source=r["ad_source"],
                    brand=r["brand"],
                )
            )
        return out

    def get_ads_by_ids(self, ad_ids: list[str]) -> dict[str, AdCreative]:
        if not ad_ids:
            return {}
        placeholders = ",".join("?" for _ in ad_ids)
        with self._connect("ads.sqlite") as conn:
            rows = conn.execute(f"SELECT * FROM ads WHERE ad_id IN ({placeholders})", ad_ids).fetchall()
        result: dict[str, AdCreative] = {}
        for r in rows:
            mp = r["media_path"] or ""
            paths = [line.strip() for line in mp.splitlines() if line.strip()]
            result[r["ad_id"]] = AdCreative(
                ad_id=r["ad_id"],
                campaign_id=r["campaign_id"],
                ad_copy=r["ad_copy"],
                cta=r["cta"],
                media_path=mp,
                media_paths=paths,
                ad_source=r["ad_source"],
                brand=r["brand"],
            )
        return result

    # --- Scopes & Deliveries ---

    def list_case_scopes(self, case_id: str) -> list[CaseScope]:
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        return [self._row_to_scope(r) for r in rows]

    def get_scopes_by_ids(self, scope_ids: list[str]) -> dict[str, CaseScope]:
        if not scope_ids:
            return {}
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM case_scopes WHERE scope_id IN ({placeholders})",
                scope_ids,
            ).fetchall()
        return {r["scope_id"]: self._row_to_scope(r) for r in rows}

    @staticmethod
    def _row_to_scope(r: sqlite3.Row) -> CaseScope:
        elig = None if r["eligible"] is None else bool(r["eligible"])
        return CaseScope(
            scope_id=r["scope_id"],
            case_id=r["case_id"],
            country=r["country"],
            region=r["region"],
            audience=r["audience"],
            platform=r["platform"],
            channel=r["channel"],
            device=r["device"],
            os=r["os"],
            language=r["language"],
            age_band=r["age_band"],
            eligible=elig,
            max_spend_usd=_parse_decimal(r["max_spend_usd"]),
        )

    def get_delivery_history(
        self,
        scope_ids: list[str],
        as_of: date,
        ad_ids: Optional[list[str]] = None,
    ) -> list[DeliveryRecord]:
        if not scope_ids:
            return []
        as_of_str = as_of.isoformat()
        sp = ",".join("?" for _ in scope_ids)
        params: list[object] = [*scope_ids, as_of_str]
        sql = f"SELECT * FROM delivery_report WHERE scope_id IN ({sp}) AND delivery_date <= ?"
        if ad_ids:
            ap = ",".join("?" for _ in ad_ids)
            sql += f" AND ad_id IN ({ap})"
            params.extend(ad_ids)
        sql += " ORDER BY delivery_id"
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_delivery(r) for r in rows]

    def get_deliveries_for_ads(self, ad_ids: list[str], as_of: date) -> list[DeliveryRecord]:
        if not ad_ids:
            return []
        ap = ",".join("?" for _ in ad_ids)
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE ad_id IN ({ap}) AND delivery_date <= ? ORDER BY delivery_id",
                [*ad_ids, as_of.isoformat()],
            ).fetchall()
        return [self._row_to_delivery(r) for r in rows]

    def get_deliveries_by_ids(self, delivery_ids: list[str], as_of: date) -> dict[str, DeliveryRecord]:
        if not delivery_ids:
            return {}
        dp = ",".join("?" for _ in delivery_ids)
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({dp}) AND delivery_date <= ?",
                [*delivery_ids, as_of.isoformat()],
            ).fetchall()
        return {r["delivery_id"]: self._row_to_delivery(r) for r in rows}

    @staticmethod
    def _row_to_delivery(r: sqlite3.Row) -> DeliveryRecord:
        return DeliveryRecord(
            delivery_id=r["delivery_id"],
            scope_id=r["scope_id"],
            delivery_date=date.fromisoformat(r["delivery_date"]),
            impressions=int(r["impressions"]),
            clicks=int(r["clicks"]),
            interactions=int(r["interactions"]) if r["interactions"] is not None else None,
            video_starts=int(r["video_starts"]) if r["video_starts"] is not None else None,
            spend_usd=Decimal(str(r["spend_usd"])),
            ad_id=r["ad_id"],
        )

    # --- Cutoff-Aware Snapshots (Outcome, Secondary, Ad Limits, AB Tests, Video) ---

    def get_outcome_reports(
        self,
        delivery_ids: list[str],
        as_of: date,
        event: Optional[str] = None,
        latest_only: bool = True,
    ) -> list[OutcomeReport]:
        """Return visible outcome reports (reported_on <= as_of), deduplicating cumulative snapshots."""
        if not delivery_ids:
            return []
        dp = ",".join("?" for _ in delivery_ids)
        params: list[object] = [*delivery_ids, as_of.isoformat()]
        sql = f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dp}) AND reported_on <= ?"
        if event is not None:
            sql += " AND event = ?"
            params.append(event)
        sql += " ORDER BY delivery_id, event, reported_on DESC, report_id DESC"
        with self._connect("outcome_reports.sqlite") as conn:
            rows = conn.execute(sql, params).fetchall()

        reports = [
            OutcomeReport(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                event=r["event"],
                stage=r["stage"],
                count=int(r["count"]) if r["count"] is not None else None,
                reported_on=date.fromisoformat(r["reported_on"]),
                settles_on=_parse_date(r["settles_on"]),
                measurement_definition=r["measurement_definition"],
            )
            for r in rows
        ]
        if not latest_only:
            return reports
        seen: set[tuple[str, str]] = set()
        latest: list[OutcomeReport] = []
        for rep in reports:
            key = (rep.delivery_id, rep.event)
            if key not in seen:
                seen.add(key)
                latest.append(rep)
        return latest

    def get_secondary_reports(
        self,
        delivery_ids: list[str],
        as_of: date,
        metric: Optional[str] = None,
        latest_only: bool = True,
    ) -> list[SecondaryReport]:
        """Return visible secondary reports (reported_on <= as_of), deduplicating cumulative snapshots."""
        if not delivery_ids:
            return []
        dp = ",".join("?" for _ in delivery_ids)
        params: list[object] = [*delivery_ids, as_of.isoformat()]
        sql = f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dp}) AND reported_on <= ?"
        if metric is not None:
            sql += " AND metric = ?"
            params.append(metric)
        sql += " ORDER BY delivery_id, metric, reported_on DESC, report_id DESC"
        with self._connect("secondary_reports.sqlite") as conn:
            rows = conn.execute(sql, params).fetchall()

        reports = [
            SecondaryReport(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                metric=r["metric"],
                numerator=int(r["numerator"]) if r["numerator"] is not None else None,
                denominator=int(r["denominator"]) if r["denominator"] is not None else None,
                window_days=int(r["window_days"]),
                reported_on=date.fromisoformat(r["reported_on"]),
                settles_on=_parse_date(r["settles_on"]),
            )
            for r in rows
        ]
        if not latest_only:
            return reports
        seen: set[tuple[str, str]] = set()
        latest: list[SecondaryReport] = []
        for rep in reports:
            key = (rep.delivery_id, rep.metric)
            if key not in seen:
                seen.add(key)
                latest.append(rep)
        return latest

    def get_ad_limits(
        self,
        scope_ids: list[str],
        as_of: date,
    ) -> tuple[dict[tuple[str, str], AdLimit], dict[tuple[str, str], list[AdLimit]]]:
        """Return (active_limits, future_effective_visible_limits) for (scope_id, ad_id)."""
        if not scope_ids:
            return {}, {}
        sp = ",".join("?" for _ in scope_ids)
        with self._connect("ad_limits.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({sp}) AND reported_on <= ? "
                "ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC, limit_id DESC",
                [*scope_ids, as_of.isoformat()],
            ).fetchall()

        active: dict[tuple[str, str], AdLimit] = {}
        future: dict[tuple[str, str], list[AdLimit]] = {}
        for r in rows:
            lim = AdLimit(
                limit_id=r["limit_id"],
                scope_id=r["scope_id"],
                ad_id=r["ad_id"],
                max_spend_usd=Decimal(str(r["max_spend_usd"])),
                remaining_capacity=int(r["remaining_capacity"]) if r["remaining_capacity"] is not None else None,
                effective_on=date.fromisoformat(r["effective_on"]),
                reported_on=date.fromisoformat(r["reported_on"]),
                reason=r["reason"],
            )
            key = (lim.scope_id, lim.ad_id)
            if lim.effective_on <= as_of:
                if key not in active:
                    active[key] = lim
            else:
                future.setdefault(key, []).append(lim)
        return active, future

    def get_completed_comparisons(self, delivery_ids: list[str], as_of: date) -> dict[str, list[AbTestArmRow]]:
        """Find all ab_tests visible by as_of involving any of delivery_ids; return ALL arms for those comparisons."""
        if not delivery_ids:
            return {}
        dp = ",".join("?" for _ in delivery_ids)
        with self._connect("ab_tests.sqlite") as conn:
            comp_rows = conn.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dp}) AND reported_on <= ?",
                [*delivery_ids, as_of.isoformat()],
            ).fetchall()
            comp_ids = [r["comparison_id"] for r in comp_rows]
            if not comp_ids:
                return {}
            cp = ",".join("?" for _ in comp_ids)
            all_rows = conn.execute(
                f"SELECT * FROM ab_tests WHERE comparison_id IN ({cp}) AND reported_on <= ? "
                "ORDER BY comparison_id, arm_id, delivery_id",
                [*comp_ids, as_of.isoformat()],
            ).fetchall()

        grouped: dict[str, list[AbTestArmRow]] = {}
        for r in all_rows:
            arm_row = AbTestArmRow(
                comparison_id=r["comparison_id"],
                arm_id=r["arm_id"],
                delivery_id=r["delivery_id"],
                assignment_method=r["assignment_method"],
                changed_element=r["changed_element"],
                held_fixed=r["held_fixed"],
                reported_on=date.fromisoformat(r["reported_on"]),
            )
            grouped.setdefault(arm_row.comparison_id, []).append(arm_row)
        return grouped

    def get_video_segments(self, delivery_ids: list[str], as_of: date) -> list[VideoSegmentMetric]:
        if not delivery_ids:
            return []
        dp = ",".join("?" for _ in delivery_ids)
        with self._connect("video_segment_metrics.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dp}) AND reported_on <= ? "
                "ORDER BY delivery_id, segment_start_ms",
                [*delivery_ids, as_of.isoformat()],
            ).fetchall()
        return [
            VideoSegmentMetric(
                segment_report_id=r["segment_report_id"],
                delivery_id=r["delivery_id"],
                segment_start_ms=int(r["segment_start_ms"]),
                segment_end_ms=int(r["segment_end_ms"]),
                playbacks_at_start=int(r["playbacks_at_start"]),
                playbacks_at_end=int(r["playbacks_at_end"]),
                cta_clicks=int(r["cta_clicks"]) if r["cta_clicks"] is not None else None,
                reported_on=date.fromisoformat(r["reported_on"]),
            )
            for r in rows
        ]
