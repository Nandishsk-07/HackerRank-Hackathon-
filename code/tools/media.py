"""Multimodal creative inspection (copy, images, carousels, and timestamp-accurate video frames)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from config import Settings
from tools.repository import ReadOnlyRepository

MEDIA_PROMPT_VERSION = "v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_ms(ms: float) -> str:
    total_ms = max(0, int(round(ms)))
    secs, rem_ms = divmod(total_ms, 1000)
    mins, secs = divmod(secs, 60)
    return f"{mins:02d}:{secs:02d}.{rem_ms:03d}"


def encode_image_bytes_jpeg(img_path: Path, max_side: int = 1024) -> tuple[bytes, dict[str, Any]]:
    with Image.open(img_path) as im:
        orig_size = im.size
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), {"width": orig_size[0], "height": orig_size[1]}


def extract_video_frames(
    video_path: Path,
    requested_window_ms: Optional[tuple[int, int]] = None,
    max_frames: int = 8,
    max_side: int = 768,
) -> dict[str, Any]:
    """Decode actual video frames with OpenCV using CAP_PROP_POS_MSEC timestamps."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video asset: {video_path.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Decode candidate timestamps sequentially or by seek so we get accurate POS_MSEC
        sampled_frames: list[tuple[int, np.ndarray]] = []
        last_gray: Optional[np.ndarray] = None
        scene_scores: list[tuple[float, int, np.ndarray]] = []
        all_decoded: list[tuple[int, np.ndarray]] = []

        step = max(1, frame_count // 36) if frame_count > 36 else 1
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pos_ms = int(round(cap.get(cv2.CAP_PROP_POS_MSEC)))
            if pos_ms == 0 and idx > 0 and fps > 0:
                pos_ms = int(round(idx * 1000.0 / fps))

            in_req_window = False
            if requested_window_ms is not None:
                ws, we = requested_window_ms
                if ws <= pos_ms <= we:
                    in_req_window = True

            if idx % step == 0 or in_req_window:
                all_decoded.append((pos_ms, frame.copy()))
                gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                if last_gray is not None:
                    diff = float(np.mean(np.abs(gray.astype(np.float32) - last_gray.astype(np.float32))))
                    scene_scores.append((diff, pos_ms, frame.copy()))
                last_gray = gray
            idx += 1

        if not all_decoded:
            raise RuntimeError(f"Video produced zero decodable frames: {video_path.name}")

        duration_ms = all_decoded[-1][0]
        if duration_ms <= 0 and fps > 0 and frame_count > 0:
            duration_ms = int(round(frame_count * 1000.0 / fps))

        # Always include start, middle, end
        chosen: dict[int, np.ndarray] = {}
        chosen[all_decoded[0][0]] = all_decoded[0][1]
        chosen[all_decoded[len(all_decoded) // 2][0]] = all_decoded[len(all_decoded) // 2][1]
        chosen[all_decoded[-1][0]] = all_decoded[-1][1]

        # Prioritize frames inside requested_window_ms
        if requested_window_ms is not None:
            ws, we = requested_window_ms
            win_frames = [(t, f) for (t, f) in all_decoded if ws <= t <= we]
            if win_frames:
                chosen[win_frames[0][0]] = win_frames[0][1]
                chosen[win_frames[len(win_frames) // 2][0]] = win_frames[len(win_frames) // 2][1]
                chosen[win_frames[-1][0]] = win_frames[-1][1]

        # Fill remaining budget with top scene-change peaks (>= 700ms apart)
        for _diff, t, f in sorted(scene_scores, key=lambda x: x[0], reverse=True):
            if len(chosen) >= max_frames:
                break
            if all(abs(t - existing_t) >= 700 for existing_t in chosen):
                chosen[t] = f

        encoded: list[dict[str, Any]] = []
        for t in sorted(chosen.keys())[:max_frames]:
            rgb = cv2.cvtColor(chosen[t], cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            encoded.append(
                {
                    "timestamp_ms": t,
                    "timestamp_label": _format_ms(t),
                    "jpeg_bytes": buf.getvalue(),
                }
            )

        return {
            "duration_ms": duration_ms,
            "fps": round(fps, 2),
            "width": width,
            "height": height,
            "frames": encoded,
        }
    finally:
        cap.release()


def inspect_copy(repo: ReadOnlyRepository, ad_id: str) -> dict[str, Any]:
    """Return exact ad copy, CTA, source, and verified local media paths/hashes."""
    ads = repo.get_ads_by_ids([ad_id])
    if ad_id not in ads:
        return {"error": f"Unknown ad_id: {ad_id}"}
    ad = ads[ad_id]
    assets: list[dict[str, Any]] = []
    if ad.media_path.strip():
        try:
            paths = repo.resolve_media_paths(ad.media_path)
            for p in paths:
                assets.append(
                    {
                        "relative_path": p.relative_to(repo.dataset_dir).as_posix(),
                        "type": "video" if p.suffix.lower() in (".mp4", ".mov", ".webm") else "image",
                        "sha256": sha256_file(p),
                        "size_bytes": p.stat().st_size,
                    }
                )
        except Exception as exc:
            assets.append({"error": str(exc)})
    return {
        "ad_id": ad.ad_id,
        "campaign_id": ad.campaign_id,
        "ad_source": ad.ad_source,
        "brand": ad.brand,
        "ad_copy": ad.ad_copy,
        "cta": ad.cta,
        "assets": assets,
    }


def inspect_media(
    repo: ReadOnlyRepository,
    settings: Settings,
    ad_id: str,
    model_adapter: Any = None,
    requested_window_ms: Optional[tuple[int, int]] = None,
    question: Optional[str] = None,
    case_id: str = "media",
) -> dict[str, Any]:
    """Inspect actual local image/carousel/video bytes with VLM and SHA-256 caching."""
    ads = repo.get_ads_by_ids([ad_id])
    if ad_id not in ads:
        return {"ad_id": ad_id, "status": "error", "error": f"Ad {ad_id} not found."}
    ad = ads[ad_id]
    if not ad.media_path.strip():
        return {
            "ad_id": ad_id,
            "status": "text_only",
            "ad_copy": ad.ad_copy,
            "cta": ad.cta,
            "visual_observation": None,
        }

    try:
        paths = repo.resolve_media_paths(ad.media_path)
    except Exception as exc:
        return {"ad_id": ad_id, "status": "decode_error", "error": str(exc)}

    asset_hashes = [sha256_file(p) for p in paths]
    combined_hash = hashlib.sha256("|".join(asset_hashes).encode("utf-8")).hexdigest()
    window_key = f"{requested_window_ms[0]}_{requested_window_ms[1]}" if requested_window_ms else "full"
    cache_key = hashlib.sha256(
        f"{combined_hash}|{window_key}|{settings.llm_provider}|{settings.vision_model}|{MEDIA_PROMPT_VERSION}".encode("utf-8")
    ).hexdigest()

    cache_dir = settings.cache_dir / "media"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cache_key}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["cache_hit"] = True
        if model_adapter is not None and getattr(model_adapter, "ledger", None) is not None:
            model_adapter.ledger.record(
                case_id=case_id,
                phase=f"media_inspect:{ad_id}",
                provider=cached.get("vision_provider") or settings.llm_provider,
                model=cached.get("vision_model") or settings.vision_model,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                latency_ms=0.0,
                cache_hit=True,
            )
        return cached

    # Decode actual media frames/images (lean resolution/frame count for 4096-ctx 6GB VRAM)
    max_side = 640 if settings.llm_provider == "ollama" else 1024
    max_frames = 4 if settings.llm_provider == "ollama" else 6
    images_for_vlm: list[dict[str, Any]] = []
    media_metadata: list[dict[str, Any]] = []
    try:
        for idx, p in enumerate(paths):
            ext = p.suffix.lower()
            rel = p.relative_to(repo.dataset_dir).as_posix()
            if ext in (".mp4", ".mov", ".webm"):
                vdata = extract_video_frames(p, requested_window_ms=requested_window_ms, max_frames=max_frames, max_side=max_side)
                media_metadata.append(
                    {
                        "path": rel,
                        "sha256": asset_hashes[idx],
                        "type": "video",
                        "duration_ms": vdata["duration_ms"],
                        "fps": vdata["fps"],
                        "dimensions": f"{vdata['width']}x{vdata['height']}",
                        "sampled_timestamps": [f["timestamp_label"] for f in vdata["frames"]],
                    }
                )
                for fr in vdata["frames"]:
                    images_for_vlm.append(
                        {
                            "label": f"{rel} @ {fr['timestamp_label']} ({fr['timestamp_ms']}ms)",
                            "jpeg_bytes": fr["jpeg_bytes"],
                        }
                    )
            else:
                jbytes, dims = encode_image_bytes_jpeg(p, max_side=max_side)
                media_metadata.append(
                    {
                        "path": rel,
                        "sha256": asset_hashes[idx],
                        "type": "image",
                        "card_index": idx + 1 if len(paths) > 1 else None,
                        "dimensions": f"{dims['width']}x{dims['height']}",
                    }
                )
                images_for_vlm.append(
                    {
                        "label": f"{rel}" + (f" (card {idx + 1}/{len(paths)})" if len(paths) > 1 else ""),
                        "jpeg_bytes": jbytes,
                    }
                )
    except Exception as exc:
        return {
            "ad_id": ad_id,
            "status": "decode_error",
            "error": str(exc),
            "media_metadata": media_metadata,
        }

    if model_adapter is None or not model_adapter.has_live_credentials():
        return {
            "ad_id": ad_id,
            "status": "decoded_no_vlm",
            "ad_copy": ad.ad_copy,
            "cta": ad.cta,
            "media_metadata": media_metadata,
            "visual_observation": None,
            "note": "Media bytes decoded and verified locally; live VLM analysis skipped because model adapter has no active credentials.",
        }

    # Call VLM on the actual decoded images/frames
    vlm_prompt = (
        f"You are inspecting ad '{ad_id}' (brand: {ad.brand}, source: {ad.ad_source}).\n"
        f"Exact catalog ad_copy: {ad.ad_copy!r}\n"
        f"Exact catalog CTA: {ad.cta!r}\n"
        f"Client focus/question: {question or 'Describe concrete visual details relevant to conversion and placement fit.'}\n\n"
        "Inspect ONLY what is directly visible in the provided image(s) or timestamped video frames.\n"
        "Return strict JSON with keys:\n"
        "- visible_scenes: list of {reference, description, on_screen_text}\n"
        "- offer_and_product_prominence: string\n"
        "- language_detected: string\n"
        "- placement_and_audience_fit: string\n"
        "- uncertainty_notes: string (explicitly note anything obscured or unobservable; never guess)\n"
    )
    try:
        vlm_resp = model_adapter.analyze_images(
            prompt=vlm_prompt,
            images=images_for_vlm,
            model=settings.vision_model,
            purpose=f"media_inspect:{ad_id}",
            case_id=case_id,
        )
        result = {
            "ad_id": ad_id,
            "status": "analyzed",
            "ad_copy": ad.ad_copy,
            "cta": ad.cta,
            "media_metadata": media_metadata,
            "visual_observation": vlm_resp["parsed_or_text"],
            "vision_provider": vlm_resp.get("provider", settings.llm_provider),
            "vision_model": vlm_resp.get("model", settings.vision_model),
            "usage": vlm_resp.get("usage"),
            "cache_hit": False,
        }
        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
    except Exception as exc:
        return {
            "ad_id": ad_id,
            "status": "vlm_error",
            "ad_copy": ad.ad_copy,
            "cta": ad.cta,
            "media_metadata": media_metadata,
            "error": str(exc),
        }
