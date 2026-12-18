"""Integration tests for local image/video decoding, timestamps, and A/B comparisons (Gate 3)."""

from __future__ import annotations

import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import Settings
from models import MarketingRequest, ObjectiveType, SecondaryOperator
from tools.comparisons import analyze_completed_comparisons, analyze_video_segments
from tools.media import encode_image_bytes_jpeg, extract_video_frames, inspect_copy, inspect_media
from tools.repository import ReadOnlyRepository


def test_real_image_and_video_decoding(tmp_path: Path) -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    settings = Settings.from_env(dataset_dir=DATASET_DIR, diagnostic_offline=True)
    object.__setattr__(settings, "cache_dir", tmp_path / "cache")

    # Video asset check (ad_13 is Starbucks video)
    copy_info = inspect_copy(repo, "ad_13")
    assert copy_info["ad_id"] == "ad_13"
    assert len(copy_info["assets"]) == 1
    assert copy_info["assets"][0]["type"] == "video"
    vpath = DATASET_DIR / copy_info["assets"][0]["relative_path"]
    vdata = extract_video_frames(vpath, requested_window_ms=(3000, 4000), max_frames=6)
    assert vdata["duration_ms"] > 0
    assert len(vdata["frames"]) >= 3
    assert all(len(f["jpeg_bytes"]) > 100 for f in vdata["frames"])
    # Ensure at least one sampled frame lies in or near requested 3000-4000ms window
    assert any(2500 <= f["timestamp_ms"] <= 4500 for f in vdata["frames"])

    # inspect_media offline check (must not invent visual claims)
    mres = inspect_media(repo, settings, "ad_13", model_adapter=None, requested_window_ms=(3000, 4000))
    assert mres["status"] == "decoded_no_vlm"
    assert mres["visual_observation"] is None

    # Image asset check (ad_28 AT&T still image)
    img_info = inspect_copy(repo, "ad_28")
    ipath = DATASET_DIR / img_info["assets"][0]["relative_path"]
    jbytes, dims = encode_image_bytes_jpeg(ipath)
    assert len(jbytes) > 100
    assert dims["width"] > 0 and dims["height"] > 0


def test_completed_comparison_and_video_segments() -> None:
    repo = ReadOnlyRepository(DATASET_DIR)
    req = MarketingRequest(
        case_id="case_01",
        campaign_id="campaign_03",
        question="Check Boston comparison",
        as_of=date(2026, 6, 5),
        decision_deadline=date(2026, 6, 7),
        budget_usd=Decimal("180"),
        objective=ObjectiveType.COST_PER_OUTCOME,
        success_event="first_fulfilled_attributed_app_order",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator=SecondaryOperator.LTE,
        secondary_limit_pct=Decimal("10"),
    )
    comps = analyze_completed_comparisons(repo, req, ["delivery_01", "delivery_02"])
    assert len(comps) == 1
    c = comps[0]
    assert c["comparison_id"] == "ab-test_01"
    assert len(c["arms"]) == 2
    arm_by_id = {a["arm_id"]: a for a in c["arms"]}
    assert arm_by_id["arm_01"]["cpa_usd"] == 6.0
    assert arm_by_id["arm_01"]["meets_limit"] is False
    assert arm_by_id["arm_02"]["cpa_usd"] == 9.0
    assert arm_by_id["arm_02"]["meets_limit"] is True

    segs = analyze_video_segments(repo, ["delivery_03"], date(2026, 6, 5))
    assert len(segs) >= 2
    seg2 = next(s for s in segs if s["segment_report_id"] == "video-segment_02")
    assert seg2["timestamp_range"] == "00:03–00:04"
    assert seg2["cta_clicks"] == 36
