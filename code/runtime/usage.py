"""Real provider usage and cost ledger plus Markdown usage report generator."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

from config import MODEL_PRICING_PER_1M


@dataclass
class UsageEvent:
    run_id: str
    case_id: str
    phase: str
    provider: str
    model: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]
    cached_tokens: Optional[int]
    latency_ms: float
    estimated_cost_usd: Optional[float]
    pricing_known: bool
    cache_hit: bool = False


class UsageLedger:
    """Thread-safe accumulator for real LLM/VLM/judge token usage and cost ceiling enforcement."""

    def __init__(self, run_id: str, max_cost_usd: Optional[float] = None) -> None:
        self.run_id = run_id
        self.max_cost_usd = max_cost_usd
        self._lock = threading.Lock()
        self._events: list[UsageEvent] = []

    @staticmethod
    def estimate_cost(model: str, input_tokens: Optional[int], output_tokens: Optional[int]) -> tuple[Optional[float], bool]:
        pricing = MODEL_PRICING_PER_1M.get(model)
        if pricing is None or input_tokens is None or output_tokens is None:
            return None, False
        in_rate = float(pricing["input_usd"])
        out_rate = float(pricing["output_usd"])
        cost = (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
        return cost, True

    def record(
        self,
        *,
        case_id: str,
        phase: str,
        provider: str,
        model: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        total_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        latency_ms: float = 0.0,
        cache_hit: bool = False,
    ) -> UsageEvent:
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        cost, known = self.estimate_cost(model, input_tokens, output_tokens)
        if cache_hit:
            cost = 0.0 if known else None
        ev = UsageEvent(
            run_id=self.run_id,
            case_id=case_id,
            phase=phase,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
            pricing_known=known,
            cache_hit=cache_hit,
        )
        with self._lock:
            self._events.append(ev)
        return ev

    def total_estimated_cost(self) -> float:
        with self._lock:
            return sum(e.estimated_cost_usd for e in self._events if e.estimated_cost_usd is not None)

    def check_cost_ceiling(self) -> None:
        if self.max_cost_usd is not None and self.total_estimated_cost() > self.max_cost_usd:
            raise RuntimeError(
                f"Estimated spend (${self.total_estimated_cost():.4f}) exceeded approved max_cost_usd (${self.max_cost_usd:.2f})."
            )

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            lines = [json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in self._events]
        path.write_text("".join(lines), encoding="utf-8", newline="\n")

    @classmethod
    def load_jsonl(cls, path: Path, run_id: str) -> "UsageLedger":
        ledger = cls(run_id=run_id)
        if not path.exists():
            return ledger
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            ledger._events.append(UsageEvent(**d))
        return ledger

    def summarize(self, num_requests: int) -> dict[str, Any]:
        with self._lock:
            events = list(self._events)
        live_events = [e for e in events if not e.cache_hit]
        by_model: dict[str, dict[str, Any]] = {}
        for e in live_events:
            key = f"{e.provider}:{e.model}"
            b = by_model.setdefault(
                key,
                {
                    "provider": e.provider,
                    "model": e.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "missing_usage_calls": 0,
                    "estimated_cost_usd": 0.0,
                    "pricing_known": True,
                },
            )
            b["calls"] += 1
            if e.input_tokens is None or e.output_tokens is None:
                b["missing_usage_calls"] += 1
            else:
                b["input_tokens"] += e.input_tokens
                b["output_tokens"] += e.output_tokens
                b["total_tokens"] += e.total_tokens or (e.input_tokens + e.output_tokens)
            if e.pricing_known and e.estimated_cost_usd is not None:
                b["estimated_cost_usd"] += e.estimated_cost_usd
            else:
                b["pricing_known"] = False

        total_calls = sum(b["calls"] for b in by_model.values())
        total_in = sum(b["input_tokens"] for b in by_model.values())
        total_out = sum(b["output_tokens"] for b in by_model.values())
        total_tok = sum(b["total_tokens"] for b in by_model.values())
        all_pricing_known = all(b["pricing_known"] for b in by_model.values()) if by_model else False
        total_cost = sum(b["estimated_cost_usd"] for b in by_model.values()) if all_pricing_known else None

        return {
            "run_id": self.run_id,
            "num_requests": num_requests,
            "total_calls": total_calls,
            "cache_hits": sum(1 for e in events if e.cache_hit),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": (total_tok / num_requests) if num_requests > 0 else 0.0,
            "estimated_total_cost_usd": total_cost,
            "estimated_cost_per_request_usd": (total_cost / num_requests) if (total_cost is not None and num_requests > 0) else None,
            "by_model": list(by_model.values()),
        }


def write_usage_report_md(
    report_path: Path,
    ledger: UsageLedger,
    num_requests: int,
    output_csv_sha256: Optional[str] = None,
    mode: str = "full",
) -> None:
    summary = ledger.summarize(num_requests)
    lines = [
        "# CampaignIQ Token Usage and Cost Report",
        "",
        f"- **Run ID:** `{summary['run_id']}`",
        f"- **Mode:** `{mode}`",
        f"- **Requests in Run:** {num_requests}",
        f"- **Output CSV SHA-256:** `{output_csv_sha256 or 'unavailable'}`",
        f"- **Total Live Model Calls:** {summary['total_calls']}",
        f"- **Media/Tool Cache Hits:** {summary['cache_hits']}",
        "",
        "## Overall Totals",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Input Tokens | {summary['total_input_tokens']:,} |",
        f"| Total Output Tokens | {summary['total_output_tokens']:,} |",
        f"| Total Tokens | {summary['total_tokens']:,} |",
        f"| Average Tokens per Request | {summary['avg_tokens_per_request']:,.2f} |",
    ]
    if summary["estimated_total_cost_usd"] is not None:
        lines.append(f"| Estimated Total Cost (USD) | ${summary['estimated_total_cost_usd']:.4f} |")
        lines.append(f"| Estimated Cost per Request (USD) | ${summary['estimated_cost_per_request_usd']:.6f} |")
    else:
        lines.append("| Estimated Total Cost (USD) | unavailable (missing model pricing or usage metadata) |")
        lines.append("| Estimated Cost per Request (USD) | unavailable |")

    lines.extend([
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) | Pricing Source |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    if not summary["by_model"]:
        lines.append("| none | none | 0 | 0 | 0 | 0 | unavailable | No live model calls recorded |")
    else:
        for b in summary["by_model"]:
            pinfo = MODEL_PRICING_PER_1M.get(b["model"])
            cost_str = f"${b['estimated_cost_usd']:.4f}" if b["pricing_known"] else "unavailable"
            src_str = f"{pinfo['source']} ({pinfo['as_of']})" if pinfo else "unavailable"
            lines.append(
                f"| {b['provider']} | `{b['model']}` | {b['calls']} | {b['input_tokens']:,} | "
                f"{b['output_tokens']:,} | {b['total_tokens']:,} | {cost_str} | {src_str} |"
            )

    lines.extend([
        "",
        "## Pricing & Accounting Notes",
        "",
        "- All token counts come directly from provider API response metadata recorded in the run usage ledger.",
        "- Retry, repair, vision, and semantic-judge calls belonging to this run are included when executed.",
        "- Models without verified pricing in `config.MODEL_PRICING_PER_1M` are reported as `unavailable` rather than `$0`.",
        "",
    ])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
