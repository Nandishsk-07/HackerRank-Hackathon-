"""Runtime configuration for CampaignIQ (hybrid local Ollama + Groq free-tier fallback)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

# Pricing table (USD per 1M tokens) with explicit source/date metadata.
# Models absent from this map report pricing as unavailable rather than guessing $0.
MODEL_PRICING_PER_1M: dict[str, dict[str, object]] = {
    "qwen3.5:4b": {
        "input_usd": 0.0,
        "output_usd": 0.0,
        "source": "Local Ollama inference on participant RTX 4050 GPU ($0 API spend)",
        "as_of": "2026-12",
    },
    "qwen2.5-coder:7b": {
        "input_usd": 0.0,
        "output_usd": 0.0,
        "source": "Local Ollama inference ($0 API spend)",
        "as_of": "2026-12",
    },
    "openai/gpt-oss-120b": {
        "input_usd": 0.0,
        "output_usd": 0.0,
        "source": "Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota)",
        "as_of": "2026-12",
    },
    "qwen/qwen3.8-27b": {
        "input_usd": 0.0,
        "output_usd": 0.0,
        "source": "Groq free-tier API ($0 expenditure within free-tier RPM/TPM quota)",
        "as_of": "2026-12",
    },
    "gemini-2.5-flash": {
        "input_usd": 0.30,
        "output_usd": 2.50,
        "source": "Google Gemini API pricing (standard paid tier, <=200k context)",
        "as_of": "2026-12",
    },
    "gemini-2.5-flash-lite": {
        "input_usd": 0.10,
        "output_usd": 0.40,
        "source": "Google Gemini API pricing (standard paid tier)",
        "as_of": "2026-12",
    },
    "gemini-2.5-pro": {
        "input_usd": 1.25,
        "output_usd": 10.00,
        "source": "Google Gemini API pricing (standard paid tier, <=200k context)",
        "as_of": "2026-12",
    },
    "gpt-4o-mini": {
        "input_usd": 0.15,
        "output_usd": 0.60,
        "source": "OpenAI API standard pricing",
        "as_of": "2026-12",
    },
    "gpt-4o": {
        "input_usd": 2.50,
        "output_usd": 10.00,
        "source": "OpenAI API standard pricing",
        "as_of": "2026-12",
    },
    "claude-sonnet-4-20250514": {
        "input_usd": 3.00,
        "output_usd": 15.00,
        "source": "Anthropic API standard pricing",
        "as_of": "2026-12",
    },
}


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings resolved from CLI args and environment / code/.env."""

    dataset_dir: Path = field(default_factory=lambda: REPO_ROOT / "dataset")
    output_path: Path = field(default_factory=lambda: REPO_ROOT / "output.csv")
    cache_dir: Path = field(default_factory=lambda: CODE_DIR / ".cache")
    trace_dir: Path = field(default_factory=lambda: CODE_DIR / "traces")
    mode: str = "full"  # "full" | "sample"
    run_id: str = "run_default"
    llm_provider: str = "ollama"
    llm_model: str = "qwen3.5:4b"
    vision_model: str = "qwen3.5:4b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 4096
    ollama_keep_alive: str = "30m"
    fallback_provider: Optional[str] = "groq"
    fallback_model: Optional[str] = "openai/gpt-oss-120b"
    fallback_vision_model: Optional[str] = "qwen/qwen3.8-27b"
    max_workers: int = 1
    max_calls_per_case: int = 8
    max_retries: int = 2
    max_cost_usd: float = 0.0
    request_timeout_s: float = 120.0
    log_level: str = "INFO"
    seed: Optional[int] = 42
    diagnostic_offline: bool = False
    resume: bool = True

    @classmethod
    def from_env(
        cls,
        *,
        dataset_dir: Optional[Path] = None,
        output_path: Optional[Path] = None,
        mode: Optional[str] = None,
        run_id: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        fallback_provider: Optional[str] = None,
        fallback_model: Optional[str] = None,
        fallback_vision_model: Optional[str] = None,
        max_workers: Optional[int] = None,
        max_calls_per_case: Optional[int] = None,
        max_retries: Optional[int] = None,
        max_cost_usd: Optional[float] = None,
        diagnostic_offline: bool = False,
        resume: bool = True,
    ) -> "Settings":
        # Load code/.env first (primary configuration) then root .env without overwriting shell vars
        for env_candidate in (CODE_DIR / ".env", REPO_ROOT / ".env"):
            if env_candidate.exists():
                load_dotenv(env_candidate, override=False)

        def _resolve_path(val: Optional[Path], env_key: str, default: Path) -> Path:
            if val is not None:
                return Path(val).resolve()
            raw = os.getenv(env_key)
            if raw:
                p = Path(raw)
                return p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
            return default.resolve()

        prov = (llm_provider or os.getenv("LLM_PROVIDER", "ollama")).lower().strip()
        default_workers = 1 if prov == "ollama" else 4
        workers_env = os.getenv("CAMPAIGNIQ_MAX_WORKERS")
        resolved_workers = (
            max_workers
            if max_workers is not None
            else (int(workers_env) if workers_env else default_workers)
        )
        # Protect 6GB GPU VRAM when primary provider is local Ollama
        if prov == "ollama" and max_workers is None:
            resolved_workers = 1

        max_cost_env = os.getenv("MAX_COST_USD") or os.getenv("CAMPAIGNIQ_MAX_COST_USD") or "0.0"
        resolved_max_cost = max_cost_usd if max_cost_usd is not None else float(max_cost_env)

        fb_prov = fallback_provider if fallback_provider is not None else os.getenv("FALLBACK_PROVIDER")
        fb_model = fallback_model if fallback_model is not None else os.getenv("FALLBACK_MODEL")
        fb_vis = fallback_vision_model if fallback_vision_model is not None else os.getenv("FALLBACK_VISION_MODEL")

        return cls(
            dataset_dir=_resolve_path(dataset_dir, "CAMPAIGNIQ_DATASET_DIR", REPO_ROOT / "dataset"),
            output_path=_resolve_path(output_path, "CAMPAIGNIQ_OUTPUT_PATH", REPO_ROOT / "output.csv"),
            cache_dir=_resolve_path(None, "CAMPAIGNIQ_CACHE_DIR", CODE_DIR / ".cache"),
            trace_dir=_resolve_path(None, "CAMPAIGNIQ_TRACE_DIR", CODE_DIR / "traces"),
            mode=mode or os.getenv("CAMPAIGNIQ_MODE", "full"),
            run_id=run_id or os.getenv("CAMPAIGNIQ_RUN_ID", "run_default"),
            llm_provider=prov,
            llm_model=llm_model or os.getenv("LLM_MODEL", "qwen3.5:4b"),
            vision_model=vision_model or os.getenv("VISION_MODEL", os.getenv("LLM_MODEL", "qwen3.5:4b")),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
            ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
            fallback_provider=fb_prov.lower().strip() if fb_prov else None,
            fallback_model=fb_model.strip() if fb_model else None,
            fallback_vision_model=fb_vis.strip() if fb_vis else None,
            max_workers=resolved_workers,
            max_calls_per_case=(
                max_calls_per_case
                if max_calls_per_case is not None
                else int(os.getenv("CAMPAIGNIQ_MAX_CALLS_PER_CASE", "8"))
            ),
            max_retries=max_retries if max_retries is not None else int(os.getenv("CAMPAIGNIQ_MAX_RETRIES", "2")),
            max_cost_usd=resolved_max_cost,
            request_timeout_s=float(os.getenv("CAMPAIGNIQ_REQUEST_TIMEOUT_S", "120")),
            log_level=os.getenv("CAMPAIGNIQ_LOG_LEVEL", "INFO"),
            diagnostic_offline=diagnostic_offline,
            resume=resume,
        )

    def get_api_key(self, provider: Optional[str] = None) -> Optional[str]:
        prov = (provider or self.llm_provider).lower()
        if prov == "ollama":
            return "local"  # No secret key required for local Ollama daemon
        if prov == "groq":
            return os.getenv("GROQ_API_KEY")
        if prov == "gemini":
            return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if prov in ("openai", "openai_compatible"):
            return os.getenv("OPENAI_API_KEY")
        if prov == "anthropic":
            return os.getenv("ANTHROPIC_API_KEY")
        return None
