"""Integration tests for read-only repository, temporal cutoffs, snapshot deduplication, and path safety."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.repository import ReadOnlyRepository


def test_cutoff_excludes_future_snapshots_and_deduplicates() -> None:
    repo = ReadOnlyRepository(DATASET_DIR)

    # delivery_1003 has an open report on 2026-12-13 (count=None) and final on 2026-12-16 (count=22)
    before = repo.get_outcome_reports(["delivery_1003"], as_of=date(2026, 12, 15), event="fulfilled_featured_multipack_order")
    assert len(before) == 1
    assert before[0].count is None
    assert before[0].reported_on == date(2026, 12, 13)

    after = repo.get_outcome_reports(["delivery_1003"], as_of=date(2026, 12, 16), event="fulfilled_featured_multipack_order")
    assert len(after) == 1
    assert after[0].count == 22
    assert after[0].reported_on == date(2026, 12, 16)

    # delivery_1000 had cumulative 140 on 2026-08-20 replaced by 70 on 2026-08-28 (latest replaces, not summed)
    d1000 = repo.get_outcome_reports(["delivery_1000"], as_of=date(2026, 8, 30), event="verified_first_sandbox_campaign_published")
    assert len(d1000) == 1
    assert d1000[0].count == 70


def test_ad_limits_effective_on_vs_reported_on() -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    # scope_1017, ad_50 has ad-limit_429 effective 2026-12-16 ($0) and ad-limit_430 reported 2026-12-17 but effective 2026-12-21
    active_dec18, future_dec18 = repo.get_ad_limits(["scope_1017"], as_of=date(2026, 12, 18))
    assert ("scope_1017", "ad_50") in active_dec18
    assert active_dec18[("scope_1017", "ad_50")].limit_id == "ad-limit_429"
    assert float(active_dec18[("scope_1017", "ad_50")].max_spend_usd) == 0.0
    assert len(future_dec18.get(("scope_1017", "ad_50"), [])) == 1
    assert future_dec18[("scope_1017", "ad_50")][0].limit_id == "ad-limit_430"

    active_dec21, _ = repo.get_ad_limits(["scope_1017"], as_of=date(2026, 12, 21))
    assert active_dec21[("scope_1017", "ad_50")].limit_id == "ad-limit_430"


def test_carousel_resolution_and_path_traversal_blocked() -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    ads = repo.get_ads_by_ids(["ad_36"])
    paths = repo.resolve_media_paths(ads["ad_36"].media_path)
    assert len(paths) == 8
    assert all(p.exists() for p in paths)

    with pytest.raises(ValueError):
        repo.resolve_media_paths("../marketing_requests.csv")
