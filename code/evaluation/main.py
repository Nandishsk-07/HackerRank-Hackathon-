"""CLI entry point for CampaignIQ independent evaluator (`python code/evaluation/main.py`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation.evaluator import (
    compare_against_sample_output,
    evaluate_predictions,
    write_evaluation_report_md,
)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CampaignIQ Independent Evaluator")
    parser.add_argument("--mode", choices=["full", "sample"], default="full")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, default=CODE_DIR / "traces")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-report", type=Path, default=None)
    parser.add_argument("--require-live-traces", action="store_true")
    args = parser.parse_args(argv)

    preds = args.predictions or (REPO_ROOT / ("output.csv" if args.mode == "full" else "sample_generated.csv"))
    report_path = args.output_report or (EVAL_DIR / ("evaluation.md" if args.mode == "full" else "sample_evaluation.md"))
    run_id = args.run_id

    result = evaluate_predictions(
        dataset_dir=args.dataset.resolve(),
        predictions_csv=preds.resolve(),
        mode=args.mode,
        trace_dir=args.trace_dir.resolve() if run_id else None,
        run_id=run_id,
        require_live_model_trace=args.require_live_traces,
    )
    sample_bench = compare_against_sample_output(args.dataset.resolve(), preds.resolve()) if args.mode == "sample" else None
    write_evaluation_report_md(report_path.resolve(), result, sample_bench=sample_bench)

    print(
        f"[Evaluator] mode={args.mode} pass={result['pass_count']}/{result['expected_count']} "
        f"fail={result['fail_count']} report={report_path}",
        flush=True,
    )
    if sample_bench:
        print(
            f"[Sample Benchmark] exact_alloc_matches={sample_bench['exact_allocation_matches']}/{sample_bench['total_sample_cases']} "
            f"unalloc_matches={sample_bench['unallocated_matches']}/{sample_bench['total_sample_cases']}",
            flush=True,
        )
    return 0 if (result["fail_count"] == 0 and not result["structural_errors"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
