"""Completed A/B comparison analysis, video segment analysis, and peer benchmark helpers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from models import (
    AbTestArmRow,
    AdCreative,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    MetricStatus,
    SecondaryOperator,
)
from tools.metrics import (
    classify_outcome_status,
    classify_secondary_status,
    combine_statuses,
    compute_cpa,
    compute_net_value_metrics,
    compute_rate_pct,
    evaluate_secondary_operator,
    pool_delivery_metrics,
)
from tools.repository import ReadOnlyRepository


def format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        total_sec = ms // 1000
        mins = total_sec // 60
        secs = total_sec % 60
        return f"{mins:02d}:{secs:02d}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def analyze_completed_comparisons(
    repo: ReadOnlyRepository,
    request: MarketingRequest,
    case_delivery_ids: list[str],
    extra_delivery_ids: Optional[list[str]] = None,
) -> list[dict[str, Any]]:
    """Analyze all visible completed A/B comparisons touching case deliveries (or campaign deliveries)."""
    search_ids = list(dict.fromkeys([*case_delivery_ids, *(extra_delivery_ids or [])]))
    if not search_ids:
        return []

    comps = repo.get_completed_comparisons(search_ids, request.as_of)
    if not comps:
        return []

    all_deliv_ids = sorted({row.delivery_id for rows in comps.values() for row in rows})
    delivs_by_id = repo.get_deliveries_by_ids(all_deliv_ids, request.as_of)
    outcomes = repo.get_outcome_reports(all_deliv_ids, request.as_of, event=request.success_event)
    secondaries = repo.get_secondary_reports(all_deliv_ids, request.as_of, metric=request.secondary_metric)
    ad_ids = sorted({d.ad_id for d in delivs_by_id.values()})
    scope_ids = sorted({d.scope_id for d in delivs_by_id.values()})
    ads_by_id = repo.get_ads_by_ids(ad_ids)
    scopes_by_id = repo.get_scopes_by_ids(scope_ids)

    results: list[dict[str, Any]] = []
    for comp_id, arm_rows in sorted(comps.items()):
        arms_grouped: dict[str, list[AbTestArmRow]] = {}
        for r in arm_rows:
            arms_grouped.setdefault(r.arm_id, []).append(r)

        arm_summaries: list[dict[str, Any]] = []
        for arm_id in sorted(arms_grouped.keys()):
            rows = arms_grouped[arm_id]
            d_ids = [r.delivery_id for r in rows]
            arm_delivs = [delivs_by_id[did] for did in d_ids if did in delivs_by_id]
            pooled = pool_delivery_metrics(
                deliveries=arm_delivs,
                outcome_reports=outcomes,
                secondary_reports=secondaries,
                success_event=request.success_event,
                secondary_metric=request.secondary_metric,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                as_of=request.as_of,
            )
            arm_ads = sorted({d.ad_id for d in arm_delivs})
            arm_scopes = sorted({d.scope_id for d in arm_delivs})
            arm_summaries.append(
                {
                    "arm_id": arm_id,
                    "delivery_ids": d_ids,
                    "ad_ids": arm_ads,
                    "scope_ids": arm_scopes,
                    "languages": sorted({scopes_by_id[sid].language for sid in arm_scopes if sid in scopes_by_id and scopes_by_id[sid].language}),
                    "regions": sorted({scopes_by_id[sid].region for sid in arm_scopes if sid in scopes_by_id and scopes_by_id[sid].region}),
                    "assignment_method": rows[0].assignment_method,
                    "changed_element": rows[0].changed_element,
                    "held_fixed": rows[0].held_fixed,
                    "reported_on": rows[0].reported_on.isoformat(),
                    "ad_copies": {aid: {"copy": ads_by_id[aid].ad_copy, "cta": ads_by_id[aid].cta, "media": ads_by_id[aid].media_paths} for aid in arm_ads if aid in ads_by_id},
                    **pooled,
                }
            )

        # Assess whether design isolates one element or compares whole multi-factor variants
        changed_texts = " ".join(a["changed_element"] for a in arm_summaries).lower()
        is_multi_factor = any(
            kw in changed_texts
            for kw in ("both", "several", "multiple", "and the ", "as well as", "different copy and")
        )
        results.append(
            {
                "comparison_id": comp_id,
                "arms": arm_summaries,
                "likely_multi_factor": is_multi_factor,
                "source_ids": [
                    comp_id,
                    *[did for a in arm_summaries for did in a["delivery_ids"]],
                ],
            }
        )
    return results


def analyze_video_segments(
    repo: ReadOnlyRepository,
    delivery_ids: list[str],
    as_of: date,
) -> list[dict[str, Any]]:
    """Return cutoff-filtered video segment metrics with exact original timestamps and CTA rates."""
    segs = repo.get_video_segments(delivery_ids, as_of)
    out: list[dict[str, Any]] = []
    for s in segs:
        cta_per_100 = (
            float((Decimal(s.cta_clicks) * Decimal("100") / Decimal(s.playbacks_at_start)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            if (s.cta_clicks is not None and s.playbacks_at_start > 0)
            else None
        )
        completion_pct = (
            float((Decimal(s.playbacks_at_end) * Decimal("100") / Decimal(s.playbacks_at_start)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            if s.playbacks_at_start > 0
            else None
        )
        out.append(
            {
                "segment_report_id": s.segment_report_id,
                "delivery_id": s.delivery_id,
                "segment_start_ms": s.segment_start_ms,
                "segment_end_ms": s.segment_end_ms,
                "timestamp_range": format_ms_range(s.segment_start_ms, s.segment_end_ms),
                "playbacks_at_start": s.playbacks_at_start,
                "playbacks_at_end": s.playbacks_at_end,
                "cta_clicks": s.cta_clicks,
                "cta_clicks_per_100_playbacks": cta_per_100,
                "segment_completion_pct": completion_pct,
                "reported_on": s.reported_on.isoformat(),
            }
        )
    return out


def get_peer_benchmarks(
    repo: ReadOnlyRepository,
    request: MarketingRequest,
) -> list[dict[str, Any]]:
    """Retrieve peer ads and their cutoff-valid deliveries/reports, strictly marked non-fundable."""
    catalog = repo.get_ad_catalog(request.campaign_id, include_peers=True)
    peers = [a for a in catalog if a.ad_source == "peer"]
    if not peers:
        return []
    peer_ids = [p.ad_id for p in peers]
    delivs = repo.get_deliveries_for_ads(peer_ids, request.as_of)
    if not delivs:
        return [
            {
                "ad_id": p.ad_id,
                "brand": p.brand,
                "ad_source": p.ad_source,
                "fundable": False,
                "ad_copy": p.ad_copy,
                "cta": p.cta,
                "media_paths": p.media_paths,
                "deliveries": [],
            }
            for p in peers
        ]

    d_ids = [d.delivery_id for d in delivs]
    scope_ids = sorted({d.scope_id for d in delivs})
    scopes = repo.get_scopes_by_ids(scope_ids)
    outcomes = repo.get_outcome_reports(d_ids, request.as_of)
    secondaries = repo.get_secondary_reports(d_ids, request.as_of)
    segments = analyze_video_segments(repo, d_ids, request.as_of)

    out_by_d: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        out_by_d.setdefault(o.delivery_id, []).append(
            {
                "report_id": o.report_id,
                "event": o.event,
                "stage": o.stage,
                "count": o.count,
                "status": classify_outcome_status(o, request.as_of).value,
                "reported_on": o.reported_on.isoformat(),
                "measurement_definition": o.measurement_definition,
            }
        )

    sec_by_d: dict[str, list[dict[str, Any]]] = {}
    for sr in secondaries:
        rate = compute_rate_pct(sr.numerator, sr.denominator)
        sec_by_d.setdefault(sr.delivery_id, []).append(
            {
                "report_id": sr.report_id,
                "metric": sr.metric,
                "numerator": sr.numerator,
                "denominator": sr.denominator,
                "rate_pct": float(rate) if rate is not None else None,
                "window_days": sr.window_days,
                "status": classify_secondary_status(sr, request.as_of).value,
                "reported_on": sr.reported_on.isoformat(),
            }
        )

    seg_by_d: dict[str, list[dict[str, Any]]] = {}
    for sg in segments:
        seg_by_d.setdefault(sg["delivery_id"], []).append(sg)

    delivs_by_ad: dict[str, list[dict[str, Any]]] = {}
    for d in delivs:
        sc = scopes.get(d.scope_id)
        delivs_by_ad.setdefault(d.ad_id, []).append(
            {
                "delivery_id": d.delivery_id,
                "scope_id": d.scope_id,
                "delivery_date": d.delivery_date.isoformat(),
                "spend_usd": float(d.spend_usd),
                "impressions": d.impressions,
                "clicks": d.clicks,
                "video_starts": d.video_starts,
                "scope_summary": {
                    "country": sc.country if sc else None,
                    "region": sc.region if sc else None,
                    "audience": sc.audience if sc else None,
                    "platform": sc.platform if sc else None,
                    "channel": sc.channel if sc else None,
                    "language": sc.language if sc else None,
                },
                "outcomes": out_by_d.get(d.delivery_id, []),
                "secondary_reports": sec_by_d.get(d.delivery_id, []),
                "video_segments": seg_by_d.get(d.delivery_id, []),
            }
        )

    return [
        {
            "ad_id": p.ad_id,
            "brand": p.brand,
            "ad_source": p.ad_source,
            "fundable": False,
            "ad_copy": p.ad_copy,
            "cta": p.cta,
            "media_paths": p.media_paths,
            "deliveries": delivs_by_ad.get(p.ad_id, []),
        }
        for p in peers
    ]
