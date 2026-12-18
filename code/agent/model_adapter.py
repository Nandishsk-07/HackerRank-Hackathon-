"""Configurable hybrid multi-provider LLM & VLM adapter (Ollama primary + Groq free-tier fallback)."""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, Optional

from config import MODEL_PRICING_PER_1M, Settings
from runtime.usage import UsageLedger


class MissingCredentialsError(RuntimeError):
    """Raised when live model inference is requested without valid provider/credentials."""


def _extract_json_block(text: str) -> Any:
    text = text.strip()
    # Strip any accidental <think>...</think> blocks from reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        s = text.find(start_ch)
        e = text.rfind(end_ch)
        if s != -1 and e > s:
            try:
                return json.loads(text[s : e + 1])
            except Exception:
                pass
    raise ValueError(f"Model response did not contain valid JSON: {text[:300]}")


class GroqQuotaPacer:
    """Thread-safe sliding-window TPM/RPM pacer for Groq free tier (~8,000 TPM)."""

    def __init__(self, max_tpm: int = 6800, max_rpm: int = 28) -> None:
        self.max_tpm = max_tpm
        self.max_rpm = max_rpm
        self._lock = threading.Lock()
        self._history: deque[tuple[float, int]] = deque()

    def wait_if_needed(self, est_tokens: int) -> None:
        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()
                while self._history and now - self._history[0][0] >= 62.0:
                    self._history.popleft()
                used_tokens = sum(tok for _, tok in self._history)
                used_reqs = len(self._history)
                if (used_tokens + est_tokens <= self.max_tpm or used_reqs == 0) and used_reqs < self.max_rpm:
                    return
                oldest_ts = self._history[0][0]
                sleep_for = max(1.0, 62.5 - (now - oldest_ts))
            time.sleep(min(sleep_for, 15.0))

    def record(self, tokens: int) -> None:
        with self._lock:
            self._history.append((time.monotonic(), max(1, tokens)))


class ModelAdapter:
    """Unified provider adapter supporting Ollama (primary), Groq (free fallback), Gemini, OpenAI, Anthropic."""

    def __init__(self, settings: Settings, ledger: Optional[UsageLedger] = None) -> None:
        self.settings = settings
        self.ledger = ledger
        self._clients: dict[str, Any] = {}
        self._ollama_ok: Optional[bool] = None
        self._groq_pacer = GroqQuotaPacer()
        self._groq_model_cooldowns: dict[str, float] = {}

    def _check_ollama_alive(self) -> bool:
        if self._ollama_ok is not None:
            return self._ollama_ok
        try:
            with urllib.request.urlopen(f"{self.settings.ollama_base_url}/api/tags", timeout=4) as resp:
                self._ollama_ok = resp.status == 200
        except Exception:
            self._ollama_ok = False
        return self._ollama_ok

    def _provider_available(self, provider: Optional[str], model: Optional[str] = None) -> bool:
        if not provider:
            return False
        p = provider.lower()
        if p == "ollama":
            return self._check_ollama_alive()
        if p == "groq":
            if not self.settings.get_api_key("groq"):
                return False
            if model and time.monotonic() < self._groq_model_cooldowns.get(model, 0.0):
                return False
            return True
        return bool(self.settings.get_api_key(p))

    def has_live_credentials(self) -> bool:
        if self.settings.diagnostic_offline:
            return False
        return self._provider_available(self.settings.llm_provider) or self._provider_available(
            self.settings.fallback_provider
        )

    def has_fallback(self) -> bool:
        fb_p = self.settings.fallback_provider
        if not fb_p:
            return False
        if fb_p == "groq":
            for m in (self.settings.fallback_model, self.settings.fallback_vision_model):
                if m and self._provider_available("groq", m):
                    return True
            return False
        return bool(self.settings.fallback_model and self._provider_available(fb_p, self.settings.fallback_model))

    def require_live_credentials(self) -> None:
        if not self.has_live_credentials():
            raise MissingCredentialsError(
                f"Neither primary provider '{self.settings.llm_provider}' nor fallback '{self.settings.fallback_provider}' "
                "is available. Start Ollama / set API keys in code/.env, or pass --diagnostic-offline."
            )

    def _guard_zero_spend_policy(self, provider: str, model: str) -> None:
        """Refuse paid cloud models if MAX_COST_USD == 0 and model is not free/local."""
        if provider == "ollama":
            return
        pricing = MODEL_PRICING_PER_1M.get(model)
        if self.settings.max_cost_usd <= 0.0:
            if pricing is None or float(pricing["input_usd"]) > 0.0 or float(pricing["output_usd"]) > 0.0:
                raise RuntimeError(
                    f"Blocked non-free model {provider}/{model} under MAX_COST_USD=${self.settings.max_cost_usd:.2f}."
                )
        if self.ledger is not None:
            self.ledger.check_cost_ceiling()

    def _get_gemini_client(self) -> Any:
        if "gemini" not in self._clients:
            from google import genai

            key = self.settings.get_api_key("gemini")
            if not key:
                raise MissingCredentialsError("Missing GEMINI_API_KEY.")
            self._clients["gemini"] = genai.Client(api_key=key)
        return self._clients["gemini"]

    def _get_openai_client(self, provider: str = "openai") -> Any:
        if provider not in self._clients:
            from openai import OpenAI

            if provider == "groq":
                key = self.settings.get_api_key("groq")
                if not key:
                    raise MissingCredentialsError("Missing GROQ_API_KEY.")
                self._clients["groq"] = OpenAI(
                    api_key=key,
                    base_url="https://api.groq.com/openai/v1",
                    timeout=self.settings.request_timeout_s,
                )
            else:
                key = self.settings.get_api_key("openai")
                if not key:
                    raise MissingCredentialsError("Missing OPENAI_API_KEY.")
                base_url = os.getenv("OPENAI_BASE_URL") or None
                self._clients["openai"] = OpenAI(
                    api_key=key, base_url=base_url, timeout=self.settings.request_timeout_s
                )
        return self._clients[provider]

    def _get_anthropic_client(self) -> Any:
        if "anthropic" not in self._clients:
            import anthropic

            key = self.settings.get_api_key("anthropic")
            if not key:
                raise MissingCredentialsError("Missing ANTHROPIC_API_KEY.")
            self._clients["anthropic"] = anthropic.Anthropic(api_key=key, timeout=self.settings.request_timeout_s)
        return self._clients["anthropic"]

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        case_id: str,
        phase: str,
        model: Optional[str] = None,
        temperature: float = 0.0,
        prefer_fallback: bool = False,
        allow_fallback: bool = True,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        self.require_live_credentials()

        targets: list[tuple[str, str]] = []
        primary_pair = (self.settings.llm_provider, model or self.settings.llm_model)
        fb_pairs: list[tuple[str, str]] = []
        if self.settings.fallback_provider and self.settings.fallback_model:
            fb_pairs.append((self.settings.fallback_provider, self.settings.fallback_model))
        if (
            self.settings.fallback_provider == "groq"
            and self.settings.fallback_vision_model
            and self.settings.fallback_vision_model != self.settings.fallback_model
        ):
            fb_pairs.append(("groq", self.settings.fallback_vision_model))

        if prefer_fallback:
            for p, m in fb_pairs:
                if self._provider_available(p, m):
                    targets.append((p, m))
            if allow_fallback and self._provider_available(*primary_pair):
                targets.append(primary_pair)
        else:
            if self._provider_available(*primary_pair):
                targets.append(primary_pair)
            if allow_fallback:
                for p, m in fb_pairs:
                    if (p, m) != primary_pair and self._provider_available(p, m):
                        targets.append((p, m))

        if not targets:
            raise MissingCredentialsError("No reachable LLM provider available.")

        last_err: Optional[Exception] = None
        fallback_reason: Optional[str] = None
        for idx_target, (prov, target_model) in enumerate(targets):
            try:
                res = self._execute_text_with_retries(
                    prov=prov,
                    target_model=target_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    case_id=case_id,
                    phase=phase,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if fallback_reason and isinstance(res.get("usage"), dict):
                    res["usage"]["fallback_reason"] = fallback_reason
                return res
            except Exception as exc:
                last_err = exc
                if idx_target == 0:
                    fallback_reason = str(exc)[:200]
                continue
        raise RuntimeError(f"All configured LLM providers failed ({targets}): {last_err}") from last_err

    def _execute_text_with_retries(
        self,
        *,
        prov: str,
        target_model: str,
        system_prompt: str,
        user_prompt: str,
        case_id: str,
        phase: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        self._guard_zero_spend_policy(prov, target_model)
        last_err: Optional[Exception] = None
        retries = 1 if prov == "ollama" else self.settings.max_retries

        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            try:
                if prov == "ollama":
                    eff_temp = 0.15 if (attempt > 0 and temperature == 0.0) else temperature
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_ollama_text(
                        target_model, system_prompt, user_prompt, eff_temp, max_tokens
                    )
                elif prov in ("groq", "openai", "openai_compatible"):
                    if prov == "groq":
                        est_in = max(200, (len(system_prompt) + len(user_prompt)) // 4 + 400)
                        self._groq_pacer.wait_if_needed(est_in)
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_openai_text(
                        prov, target_model, system_prompt, user_prompt, temperature, expect_json=True, max_tokens=max_tokens
                    )
                    if prov == "groq":
                        self._groq_pacer.record(tot_tok or est_in)
                elif prov == "gemini":
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_gemini_text(
                        target_model, system_prompt, user_prompt, temperature, expect_json=True
                    )
                elif prov == "anthropic":
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_anthropic_text(
                        target_model, system_prompt, user_prompt, temperature
                    )
                else:
                    raise ValueError(f"Unsupported LLM provider: {prov}")

                latency_ms = (time.perf_counter() - t0) * 1000.0
                usage_ev = None
                if self.ledger is not None:
                    usage_ev = self.ledger.record(
                        case_id=case_id,
                        phase=phase,
                        provider=prov,
                        model=target_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        cached_tokens=cached_tok,
                        latency_ms=latency_ms,
                    )
                parsed = _extract_json_block(raw_text)
                if isinstance(parsed, list):
                    if len(parsed) == 1 and isinstance(parsed[0], dict):
                        parsed = parsed[0]
                    elif parsed and all(isinstance(item, dict) for item in parsed):
                        merged: dict[str, Any] = {}
                        for item in parsed:
                            merged.update(item)
                        if merged.keys() & {
                            "rationale",
                            "evidence_refs_json",
                            "creative_recommendations_json",
                            "comparisons_json",
                            "intent",
                            "requested_tools",
                        }:
                            parsed = merged
                        else:
                            raise ValueError(f"Expected JSON object from model, got list ({len(parsed)} items)")
                    else:
                        raise ValueError(f"Expected JSON object from model, got list ({len(parsed)} items)")
                elif not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object from model, got {type(parsed).__name__}")
                return {
                    "parsed": parsed,
                    "raw_text": raw_text,
                    "usage": {
                        "provider": prov,
                        "model": target_model,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "total_tokens": tot_tok,
                        "estimated_cost_usd": usage_ev.estimated_cost_usd if usage_ev else None,
                    },
                }
            except Exception as exc:
                last_err = exc
                err_low = str(exc).lower()
                if prov == "groq" and ("429" in str(exc) or "rate limit" in err_low or "tokens per day" in err_low):
                    self._groq_model_cooldowns[target_model] = time.monotonic() + (
                        1200.0 if ("per day" in err_low or "tpd" in err_low) else 65.0
                    )
                    raise RuntimeError(f"Groq rate limit hit ({prov}/{target_model}): {last_err}") from last_err
                if attempt < retries:
                    wait_s = 0.5 if prov == "ollama" else min(15.0, 2.0 * (2**attempt))
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Model call failed ({prov}/{target_model}): {last_err}") from last_err
        raise RuntimeError(f"Unreachable: {last_err}")

    def analyze_images(
        self,
        *,
        prompt: str,
        images: list[dict[str, Any]],
        model: Optional[str] = None,
        purpose: str = "media",
        case_id: str = "media",
        prefer_fallback: bool = False,
        allow_fallback: bool = True,
    ) -> dict[str, Any]:
        self.require_live_credentials()

        targets: list[tuple[str, str]] = []
        primary_pair = (self.settings.llm_provider, model or self.settings.vision_model)
        fb_vis = self.settings.fallback_vision_model or self.settings.fallback_model
        fb_pair = (self.settings.fallback_provider, fb_vis) if (self.settings.fallback_provider and fb_vis) else None

        if prefer_fallback and fb_pair and self._provider_available(*fb_pair):
            targets.append(fb_pair)
            if allow_fallback and self._provider_available(*primary_pair):
                targets.append(primary_pair)
        else:
            if self._provider_available(*primary_pair):
                targets.append(primary_pair)
            if allow_fallback and fb_pair and fb_pair != primary_pair and self._provider_available(*fb_pair):
                targets.append(fb_pair)

        last_err: Optional[Exception] = None
        for prov, target_model in targets:
            try:
                return self._execute_vision_with_retries(
                    prov=prov,
                    target_model=target_model,
                    prompt=prompt,
                    images=images,
                    purpose=purpose,
                    case_id=case_id,
                )
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"All vision providers failed ({targets}): {last_err}") from last_err

    def _execute_vision_with_retries(
        self,
        *,
        prov: str,
        target_model: str,
        prompt: str,
        images: list[dict[str, Any]],
        purpose: str,
        case_id: str,
    ) -> dict[str, Any]:
        self._guard_zero_spend_policy(prov, target_model)
        retries = 1 if prov == "ollama" else self.settings.max_retries
        last_err: Optional[Exception] = None

        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            try:
                if prov == "ollama":
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_ollama_vision(
                        target_model, prompt, images
                    )
                elif prov in ("groq", "openai", "openai_compatible"):
                    if prov == "groq":
                        est_in = max(800, len(prompt) // 4 + 1400 * len(images))
                        self._groq_pacer.wait_if_needed(est_in)
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_openai_vision(
                        prov, target_model, prompt, images
                    )
                    if prov == "groq":
                        self._groq_pacer.record(tot_tok or est_in)
                elif prov == "gemini":
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_gemini_vision(
                        target_model, prompt, images
                    )
                elif prov == "anthropic":
                    raw_text, in_tok, out_tok, tot_tok, cached_tok = self._call_anthropic_vision(
                        target_model, prompt, images
                    )
                else:
                    raise ValueError(f"Unsupported vision provider: {prov}")

                latency_ms = (time.perf_counter() - t0) * 1000.0
                usage_ev = None
                if self.ledger is not None:
                    usage_ev = self.ledger.record(
                        case_id=case_id,
                        phase=purpose,
                        provider=prov,
                        model=target_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        cached_tokens=cached_tok,
                        latency_ms=latency_ms,
                    )
                try:
                    parsed_or_text = _extract_json_block(raw_text)
                except Exception:
                    parsed_or_text = raw_text
                return {
                    "parsed_or_text": parsed_or_text,
                    "raw_text": raw_text,
                    "provider": prov,
                    "model": target_model,
                    "usage": {
                        "provider": prov,
                        "model": target_model,
                        "input_tokens": in_tok,
                        "output_tokens": out_tok,
                        "total_tokens": tot_tok,
                        "estimated_cost_usd": usage_ev.estimated_cost_usd if usage_ev else None,
                    },
                }
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(min(15.0, 2.0 * (2**attempt)))
                    continue
                raise RuntimeError(f"Vision call failed ({prov}/{target_model}): {last_err}") from last_err
        raise RuntimeError(f"Unreachable: {last_err}")

    # --- Provider-specific Implementations ---

    def _call_ollama_text(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        est_in = max(400, (len(system_prompt) + len(user_prompt)) // 3)
        safe_predict = max(650, min(max(max_tokens, 1400), self.settings.ollama_num_ctx - est_in - 64))
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {
                "num_ctx": self.settings.ollama_num_ctx,
                "temperature": temperature,
                "repeat_penalty": 1.08,
                "num_predict": safe_predict,
            },
        }
        req = urllib.request.Request(
            f"{self.settings.ollama_base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.settings.request_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Ollama HTTP {exc.code}: {body}") from exc
        text = (data.get("message") or {}).get("content", "")
        in_tok = data.get("prompt_eval_count")
        out_tok = data.get("eval_count")
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return text, in_tok, out_tok, tot_tok, None

    def _call_ollama_vision(
        self, model: str, prompt: str, images: list[dict[str, Any]]
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        # Cap frames to 4 for 4096-token 6GB VRAM context
        capped = images[:4]
        labels = "\n".join(f"- Image {i + 1}: {img['label']}" for i, img in enumerate(capped))
        full_prompt = f"{prompt}\n\nProvided frames/images:\n{labels}"
        b64_list = [base64.b64encode(img["jpeg_bytes"]).decode("ascii") for img in capped]
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": full_prompt, "images": b64_list}],
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {
                "num_ctx": self.settings.ollama_num_ctx,
                "temperature": 0.0,
                "num_predict": 700,
            },
        }
        req = urllib.request.Request(
            f"{self.settings.ollama_base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.settings.request_timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = (data.get("message") or {}).get("content", "")
        in_tok = data.get("prompt_eval_count")
        out_tok = data.get("eval_count")
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return text, in_tok, out_tok, tot_tok, None

    def _call_gemini_text(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float, expect_json: bool
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        from google.genai import types

        client = self._get_gemini_client()
        cfg = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            response_mime_type="application/json" if expect_json else "text/plain",
        )
        resp = client.models.generate_content(model=model, contents=user_prompt, config=cfg)
        um = getattr(resp, "usage_metadata", None)
        return (
            resp.text or "",
            getattr(um, "prompt_token_count", None) if um else None,
            getattr(um, "candidates_token_count", None) if um else None,
            getattr(um, "total_token_count", None) if um else None,
            getattr(um, "cached_content_token_count", None) if um else None,
        )

    def _call_gemini_vision(
        self, model: str, prompt: str, images: list[dict[str, Any]]
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        from google.genai import types

        client = self._get_gemini_client()
        parts: list[Any] = [prompt]
        for img in images:
            parts.append(f"Frame/Asset: {img['label']}")
            parts.append(types.Part.from_bytes(data=img["jpeg_bytes"], mime_type="image/jpeg"))
        cfg = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        resp = client.models.generate_content(model=model, contents=parts, config=cfg)
        um = getattr(resp, "usage_metadata", None)
        return (
            resp.text or "",
            getattr(um, "prompt_token_count", None) if um else None,
            getattr(um, "candidates_token_count", None) if um else None,
            getattr(um, "total_token_count", None) if um else None,
            getattr(um, "cached_content_token_count", None) if um else None,
        )

    def _call_openai_text(
        self,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        expect_json: bool,
        max_tokens: int = 1200,
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        client = self._get_openai_client(provider)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": (
                min(max_tokens, 900)
                if (provider == "groq" and "qwen" in model.lower())
                else (max(max_tokens, 1500) if provider == "groq" else max_tokens)
            ),
        }
        if provider == "groq" and "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
        if expect_json:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if "reasoning_effort" in msg or (expect_json and "response_format" in msg):
                kwargs.pop("reasoning_effort", None)
                if expect_json and "response_format" in msg:
                    kwargs.pop("response_format", None)
                resp = client.chat.completions.create(**kwargs)
            else:
                raise
        u = resp.usage
        in_tok = getattr(u, "prompt_tokens", None) if u else None
        out_tok = getattr(u, "completion_tokens", None) if u else None
        tot_tok = getattr(u, "total_tokens", None) if u else None
        return resp.choices[0].message.content or "", in_tok, out_tok, tot_tok, None

    def _call_openai_vision(
        self, provider: str, model: str, prompt: str, images: list[dict[str, Any]]
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        client = self._get_openai_client(provider)
        capped = images[:4]
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in capped:
            content.append({"type": "text", "text": f"Frame/Asset: {img['label']}"})
            b64 = base64.b64encode(img["jpeg_bytes"]).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
            max_tokens=800,
        )
        u = resp.usage
        return (
            resp.choices[0].message.content or "",
            getattr(u, "prompt_tokens", None) if u else None,
            getattr(u, "completion_tokens", None) if u else None,
            getattr(u, "total_tokens", None) if u else None,
            None,
        )

    def _call_anthropic_text(
        self, model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        client = self._get_anthropic_client()
        resp = client.messages.create(
            model=model,
            max_tokens=2048,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        u = resp.usage
        in_tok = getattr(u, "input_tokens", None) if u else None
        out_tok = getattr(u, "output_tokens", None) if u else None
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return text, in_tok, out_tok, tot_tok, None

    def _call_anthropic_vision(
        self, model: str, prompt: str, images: list[dict[str, Any]]
    ) -> tuple[str, Optional[int], Optional[int], Optional[int], Optional[int]]:
        client = self._get_anthropic_client()
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images[:4]:
            content.append({"type": "text", "text": f"Frame/Asset: {img['label']}"})
            b64 = base64.b64encode(img["jpeg_bytes"]).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            )
        resp = client.messages.create(
            model=model,
            max_tokens=1500,
            temperature=0.0,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        u = resp.usage
        in_tok = getattr(u, "input_tokens", None) if u else None
        out_tok = getattr(u, "output_tokens", None) if u else None
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return text, in_tok, out_tok, tot_tok, None
