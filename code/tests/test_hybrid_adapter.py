"""Tests for hybrid Ollama + Groq configuration, zero-cost policy guard, and fallback routing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.model_adapter import ModelAdapter, _extract_json_block
from config import Settings
from runtime.usage import UsageLedger


def test_zero_spend_policy_blocks_paid_models() -> None:
    cfg = Settings(
        llm_provider="ollama",
        llm_model="qwen3.5:4b",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        max_cost_usd=0.0,
    )
    adapter = ModelAdapter(cfg)
    # Free local and Groq free-tier allowed
    adapter._guard_zero_spend_policy("ollama", "qwen3.5:4b")
    adapter._guard_zero_spend_policy("groq", "openai/gpt-oss-120b")
    # Paid model blocked under MAX_COST_USD=0
    with pytest.raises(RuntimeError, match="Blocked non-free model"):
        adapter._guard_zero_spend_policy("openai", "gpt-4o")


def test_extract_json_strips_think_tags() -> None:
    raw = '<think>reasoning here</think>\n```json\n{"ok": true, "n": 2}\n```'
    assert _extract_json_block(raw) == {"ok": True, "n": 2}


def test_hybrid_fallback_records_actual_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        llm_provider="ollama",
        llm_model="qwen3.5:4b",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        max_cost_usd=0.0,
        max_retries=0,
    )
    ledger = UsageLedger("test_hybrid", max_cost_usd=0.0)
    adapter = ModelAdapter(cfg, ledger=ledger)

    monkeypatch.setattr(adapter, "_provider_available", lambda p, m=None: p in ("ollama", "groq"))
    monkeypatch.setattr(adapter, "_call_ollama_text", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("oom")))
    monkeypatch.setattr(adapter, "_call_openai_text", lambda *a, **kw: ('{"status":"from_groq"}', 100, 20, 120, None))

    out = adapter.generate_json(system_prompt="s", user_prompt="u", case_id="c1", phase="intent")
    assert out["parsed"] == {"status": "from_groq"}
    assert out["usage"]["provider"] == "groq"
    assert out["usage"]["model"] == "openai/gpt-oss-120b"
    summary = ledger.summarize(1)
    assert summary["total_calls"] == 1
    assert summary["by_model"][0]["provider"] == "groq"


def test_non_dict_json_unwrap_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        llm_provider="ollama",
        llm_model="qwen3.5:4b",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-120b",
        max_cost_usd=0.0,
        max_retries=0,
    )
    adapter = ModelAdapter(cfg, ledger=UsageLedger("test_unwrap", max_cost_usd=0.0))
    monkeypatch.setattr(adapter, "_provider_available", lambda p, m=None: p in ("ollama", "groq"))
    monkeypatch.setattr(adapter, "_call_ollama_text", lambda *a, **kw: ('[{"status":"unwrapped"}]', 50, 10, 60, None))
    out = adapter.generate_json(system_prompt="s", user_prompt="u", case_id="c1", phase="synthesis")
    assert out["parsed"] == {"status": "unwrapped"}

    monkeypatch.setattr(adapter, "_call_ollama_text", lambda *a, **kw: ('["bad","list"]', 50, 10, 60, None))
    monkeypatch.setattr(adapter, "_call_openai_text", lambda *a, **kw: ('{"status":"recovered"}', 50, 10, 60, None))
    out2 = adapter.generate_json(system_prompt="s", user_prompt="u", case_id="c2", phase="synthesis")
    assert out2["parsed"] == {"status": "recovered"}
    assert out2["usage"]["provider"] == "groq"
