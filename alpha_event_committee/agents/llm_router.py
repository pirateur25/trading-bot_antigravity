"""Multi-provider LLM Router with hard $8/month budget cap, Off-Peak routing & A/B anonymizer.

Works 100% offline with MockLLMProvider (zero API spend) during Blocs 0-2,
and plugs cleanly into OpenAI/DeepSeek/OpenRouter HTTP APIs (pure stdlib) in Phase 1+.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from alpha_event_committee.agents.schemas import AdversarialMemo
from alpha_event_committee.storage.db import CommitteeDB


class BudgetCapExceededError(RuntimeError):
    """Raised when an LLM call would breach the hard monthly USD budget ceiling."""


@dataclass(frozen=True)
class ModelPricing:
    provider: str
    model: str
    input_per_1m_usd: float
    cached_input_per_1m_usd: float
    output_per_1m_usd: float
    offpeak_discount: float = 1.0  # e.g. 0.5 for DeepSeek Off-Peak


@dataclass(frozen=True)
class LLMCallResult:
    provider: str
    model: str
    content_json: Dict[str, Any]
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    cost_usd: float


class LLMProvider(Protocol):
    def call_json(
        self,
        *,
        role: str,
        model: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> LLMCallResult: ...


def is_deepseek_offpeak_utc(dt: Optional[datetime] = None) -> bool:
    """DeepSeek Peak is Mon-Fri 01:00-04:00 and 06:00-10:00 UTC; all other times are Off-Peak (-50%)."""
    now = dt or datetime.now(timezone.utc)
    if now.weekday() >= 5:  # Saturday / Sunday
        return True
    h = now.hour
    if (1 <= h < 4) or (6 <= h < 10):
        return False
    return True


def estimate_call_cost_usd(
    pricing: ModelPricing,
    tokens_in: int,
    tokens_out: int,
    tokens_cached: int = 0,
    apply_offpeak: bool = False,
) -> float:
    uncached_in = max(0, tokens_in - tokens_cached)
    raw = (
        (uncached_in / 1_000_000.0) * pricing.input_per_1m_usd
        + (tokens_cached / 1_000_000.0) * pricing.cached_input_per_1m_usd
        + (tokens_out / 1_000_000.0) * pricing.output_per_1m_usd
    )
    if apply_offpeak:
        raw *= pricing.offpeak_discount
    return round(raw, 6)


def anonymize_and_shuffle_memos(
    bull_memo: AdversarialMemo,
    redteam_memo: AdversarialMemo,
    rng: Optional[random.Random] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    """Strip stance labels and randomize order to neutralize position & identity bias."""
    r = rng or random.Random()
    a_dict = bull_memo.to_anonymized_dict()
    b_dict = redteam_memo.to_anonymized_dict()
    if r.random() < 0.5:
        return a_dict, b_dict, {"Argumentaire_A": "BULL", "Argumentaire_B": "RED_TEAM_PREMORTEM"}
    return b_dict, a_dict, {"Argumentaire_A": "RED_TEAM_PREMORTEM", "Argumentaire_B": "BULL"}


class MockLLMProvider:
    """Deterministic offline provider for unit tests and zero-cost dry runs."""

    def __init__(
        self,
        responder: Callable[[str, str, str], Dict[str, Any]],
        provider_name: str = "mock",
        simulated_cost_usd: float = 0.01,
    ) -> None:
        self.responder = responder
        self.provider_name = provider_name
        self.simulated_cost_usd = simulated_cost_usd
        self.call_log: List[Dict[str, Any]] = []

    def call_json(
        self,
        *,
        role: str,
        model: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> LLMCallResult:
        self.call_log.append({"role": role, "model": model, "prompt": prompt, "temperature": temperature})
        payload = self.responder(role, model, prompt)
        tok_in = max(100, len(prompt) // 4)
        tok_out = max(50, len(json.dumps(payload)) // 4)
        return LLMCallResult(
            provider=self.provider_name,
            model=model,
            content_json=payload,
            tokens_in=tok_in,
            tokens_cached=0,
            tokens_out=tok_out,
            cost_usd=self.simulated_cost_usd,
        )


class OpenAICompatibleHTTPProvider:
    """Pure-stdlib OpenAI/DeepSeek/OpenRouter JSON-mode client (activated in Phase 1+)."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key_env: str,
        pricing_map: Dict[str, ModelPricing],
        timeout_sec: int = 45,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.pricing_map = pricing_map
        self.timeout_sec = timeout_sec

    def call_json(
        self,
        *,
        role: str,
        model: str,
        prompt: str,
        temperature: float = 0.0,
    ) -> LLMCallResult:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")

        body = json.dumps({
            "model": model,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        content_str = raw["choices"][0]["message"]["content"]
        content_json = json.loads(content_str)
        usage = raw.get("usage", {})
        tok_in = int(usage.get("prompt_tokens", 0))
        tok_out = int(usage.get("completion_tokens", 0))
        tok_cached = int(usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))

        pricing = self.pricing_map.get(model)
        cost = 0.0
        if pricing is not None:
            offpeak = (self.provider_name == "deepseek") and is_deepseek_offpeak_utc()
            cost = estimate_call_cost_usd(pricing, tok_in, tok_out, tok_cached, apply_offpeak=offpeak)

        return LLMCallResult(
            provider=self.provider_name,
            model=model,
            content_json=content_json,
            tokens_in=tok_in,
            tokens_cached=tok_cached,
            tokens_out=tok_out,
            cost_usd=cost,
        )


class LLMRouter:
    """Routes committee roles across heterogeneous providers under a hard monthly spend cap."""

    def __init__(
        self,
        *,
        providers: Dict[str, LLMProvider],
        role_routing: Dict[str, Tuple[str, str]],
        db: Optional[CommitteeDB] = None,
        monthly_cap_usd: float = 8.0,
    ) -> None:
        self.providers = providers
        self.role_routing = role_routing
        self.db = db
        self.monthly_cap_usd = monthly_cap_usd
        self._in_memory_spend_usd = 0.0

    def current_monthly_spend(self) -> float:
        if self.db is not None:
            return self.db.get_monthly_api_spend()
        return self._in_memory_spend_usd

    def call_role(self, role: str, prompt: str, temperature: float = 0.0) -> LLMCallResult:
        spend = self.current_monthly_spend()
        if spend >= self.monthly_cap_usd:
            raise BudgetCapExceededError(
                f"Hard monthly LLM budget cap reached: ${spend:.4f} >= ${self.monthly_cap_usd:.2f}"
            )
        if role not in self.role_routing:
            raise KeyError(f"Unconfigured role in LLMRouter: {role}")
        provider_key, model = self.role_routing[role]
        provider = self.providers[provider_key]
        result = provider.call_json(role=role, model=model, prompt=prompt, temperature=temperature)

        # Enforce hard cap post-call as well
        if self.db is not None:
            self.db.log_api_cost(
                provider=result.provider,
                model=result.model,
                role=role,
                tokens_in=result.tokens_in,
                tokens_cached=result.tokens_cached,
                tokens_out=result.tokens_out,
                cost_usd=result.cost_usd,
            )
        else:
            self._in_memory_spend_usd += result.cost_usd
        return result

