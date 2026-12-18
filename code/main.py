"""CampaignIQ CLI and programmatic API entry point (`python code/main.py`)."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

# Ensure code/ is importable regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.model_adapter import MissingCredentialsError, ModelAdapter
from agent.orchestrator import CampaignOrchestrator
from agent.prompts import PROMPT_VERSION
from config import Settings
from models import CampaignPlan, MarketingRequest
from runtime.tracing import CaseTracer, sha256_file, utc_now_iso, write_run_manifest
from runtime.usage import UsageLedger, write_usage_report_md
from runtime.writer import CheckpointStore, write_csv_atomic
from tools.repository import ReadOnlyRepository


def solve(
    request: MarketingRequest,
    *,
    settings: Optional[Settings] = None,
    repo: Optional[ReadOnlyRepository] = None,
    ledger: Optional[UsageLedger] = None,
) -> CampaignPlan:
    """Programmatic API: solve one MarketingRequest into a validated CampaignPlan."""
    cfg = settings or Settings.from_env()
    repository = repo or ReadOnlyRepository(cfg.dataset_dir)
    adapter = ModelAdapter(cfg, ledger=ledger)
    orchestrator = CampaignOrchestrator(repository, cfg, adapter)
    tracer = CaseTracer(cfg.trace_dir, cfg.run_id, request.case_id)
    return orchestrator.solve(request, tracer=tracer)


def _compute_run_fingerprint(settings: Settings, requests: list[MarketingRequest]) -> str:
    h = hashlib.sha256()
    h.update(
        f"{settings.mode}|{settings.llm_provider}|{settings.llm_model}|{settings.vision_model}|"
        f"{settings.fallback_provider}|{settings.fallback_model}|{settings.ollama_num_ctx}|"
        f"{PROMPT_VERSION}|{settings.diagnostic_offline}".encode("utf-8")
    )
    for r in requests:
        h.update(f"{r.case_id}:{r.as_of.isoformat()}:{r.budget_usd}".encode("utf-8"))
    return h.hexdigest()[:16]


def run_pipeline(settings: Settings, case_ids_filter: Optional[list[str]] = None) -> Path:
    repo = ReadOnlyRepository(settings.dataset_dir)
    requests = repo.load_requests(mode=settings.mode)
    if case_ids_filter:
        fset = set(case_ids_filter)
        requests = [r for r in requests if r.case_id in fset]
        if not requests:
            raise ValueError(f"No matching case_ids found for filter: {case_ids_filter}")

    ledger_path = settings.trace_dir / settings.run_id / "usage.jsonl"
    ledger = UsageLedger.load_jsonl(ledger_path, settings.run_id) if settings.resume else UsageLedger(settings.run_id, settings.max_cost_usd)
    ledger.max_cost_usd = settings.max_cost_usd

    adapter = ModelAdapter(settings, ledger=ledger)
    if not settings.diagnostic_offline:
        adapter.require_live_credentials()

    fingerprint = _compute_run_fingerprint(settings, requests)
    checkpoints = CheckpointStore(settings.cache_dir, settings.run_id, fingerprint)
    orchestrator = CampaignOrchestrator(repo, settings, adapter)

    plans_by_id: dict[str, CampaignPlan] = {}
    pending_requests: list[MarketingRequest] = []
    for req in requests:
        if settings.resume:
            cached_plan = checkpoints.get(req.case_id)
            if cached_plan is not None:
                plans_by_id[req.case_id] = cached_plan
                continue
        pending_requests.append(req)

    print(
        f"[CampaignIQ] run_id={settings.run_id} mode={settings.mode} total={len(requests)} "
        f"resumed={len(plans_by_id)} pending={len(pending_requests)} "
        f"primary={settings.llm_provider}/{settings.llm_model} "
        f"fallback={settings.fallback_provider}/{settings.fallback_model} "
        f"workers={settings.max_workers} max_cost=${settings.max_cost_usd:.2f} "
        f"diagnostic_offline={settings.diagnostic_offline}",
        flush=True,
    )

    def _run_one(req: MarketingRequest) -> CampaignPlan:
        tracer = CaseTracer(settings.trace_dir, settings.run_id, req.case_id)
        plan = orchestrator.solve(req, tracer=tracer)
        if checkpoints is not None:
            checkpoints.put(plan)
        return plan

    errors: list[tuple[str, str]] = []
    workers = max(1, min(settings.max_workers, len(pending_requests) or 1))
    if workers == 1:
        for idx, req in enumerate(pending_requests, 1):
            try:
                plans_by_id[req.case_id] = _run_one(req)
                if idx % 10 == 0 or idx == len(pending_requests):
                    ledger.save_jsonl(ledger_path)
                    print(f"  completed {idx}/{len(pending_requests)} (est_cost=${ledger.total_estimated_cost():.4f})", flush=True)
            except Exception as exc:
                errors.append((req.case_id, str(exc)))
                print(f"  ERROR {req.case_id}: {exc}", file=sys.stderr, flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, req): req.case_id for req in pending_requests}
            done_cnt = 0
            for fut in as_completed(futs):
                cid = futs[fut]
                done_cnt += 1
                try:
                    plans_by_id[cid] = fut.result()
                except Exception as exc:
                    errors.append((cid, str(exc)))
                    print(f"  ERROR {cid}: {exc}", file=sys.stderr, flush=True)
                if done_cnt % 10 == 0 or done_cnt == len(pending_requests):
                    print(f"  completed {done_cnt}/{len(pending_requests)} (est_cost=${ledger.total_estimated_cost():.4f})", flush=True)

    ledger.save_jsonl(ledger_path)

    if errors:
        raise RuntimeError(f"{len(errors)} case(s) failed; refusing to write partial CSV. First errors: {errors[:5]}")

    ordered_ids = [r.case_id for r in requests]
    write_csv_atomic([plans_by_id[cid] for cid in ordered_ids], settings.output_path, ordered_ids)

    out_sha = sha256_file(settings.output_path)
    write_run_manifest(
        settings.trace_dir,
        settings.run_id,
        {
            "run_id": settings.run_id,
            "mode": settings.mode,
            "timestamp": utc_now_iso(),
            "provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "vision_model": settings.vision_model,
            "diagnostic_offline": settings.diagnostic_offline,
            "fingerprint": fingerprint,
            "request_count": len(ordered_ids),
            "output_path": str(settings.output_path),
            "output_sha256": out_sha,
            "usage_summary": ledger.summarize(len(ordered_ids)),
        },
    )
    if not case_ids_filter:
        usage_report_path = CODE_DIR / "evaluation" / ("usage_report.md" if settings.mode == "full" else "sample_usage_report.md")
        write_usage_report_md(usage_report_path, ledger, len(ordered_ids), output_csv_sha256=out_sha, mode=settings.mode)

    print(f"[CampaignIQ] Wrote {len(ordered_ids)} rows to {settings.output_path} (sha256={out_sha[:12]}...)", flush=True)
    return settings.output_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CampaignIQ Marketing Budget Decision Agent")
    parser.add_argument("--mode", choices=["full", "sample"], default="full", help="Run full scored requests or 37 sample requests.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to dataset directory.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (defaults to repo root output.csv).")
    parser.add_argument("--run-id", type=str, default=None, help="Unique run identifier.")
    parser.add_argument("--case-id", nargs="*", default=None, help="Optional subset of case_ids for targeted debugging.")
    parser.add_argument("--provider", type=str, default=None, help="LLM provider (gemini, openai, anthropic).")
    parser.add_argument("--model", type=str, default=None, help="Text LLM model name.")
    parser.add_argument("--vision-model", type=str, default=None, help="Vision VLM model name.")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent workers.")
    parser.add_argument("--max-cost-usd", type=float, default=None, help="Approved spend ceiling in USD.")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint resume.")
    parser.add_argument("--diagnostic-offline", action="store_true", help="Non-LLM deterministic diagnostic mode (never for official submission).")
    args = parser.parse_args(argv)

    run_id = args.run_id or (f"{args.mode}_diagnostic" if args.diagnostic_offline else f"{args.mode}_run")
    settings = Settings.from_env(
        dataset_dir=args.dataset,
        output_path=args.output,
        mode=args.mode,
        run_id=run_id,
        llm_provider=args.provider,
        llm_model=args.model,
        vision_model=args.vision_model,
        max_workers=args.workers,
        max_cost_usd=args.max_cost_usd,
        diagnostic_offline=args.diagnostic_offline,
        resume=not args.no_resume,
    )
    try:
        run_pipeline(settings, case_ids_filter=args.case_id)
        return 0
    except MissingCredentialsError as exc:
        print(f"[CampaignIQ] CREDENTIALS REQUIRED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
