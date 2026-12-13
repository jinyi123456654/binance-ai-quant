"""Committee latency fixes: concurrency, output caps, per-call timeout."""

from __future__ import annotations

import asyncio
import time

import pytest

from backend.agents.llm_client import (
    ROLE_MAX_OUTPUT_TOKENS,
    ROLE_TIMEOUT_SECONDS,
    LLMCallError,
    UnifiedLLMClient,
)
from backend.config import AgentModelRoute, LLMConfig


def _cfg() -> LLMConfig:
    cfg = LLMConfig()
    cfg.deepseek_api_key = "test-key"
    return cfg


def test_semaphore_allows_committee_parallelism():
    client = UnifiedLLMClient(budget_path="/tmp/test_budget_speed.json")
    # 11-call committee must not serialize into ~6 waves (was Semaphore(2)).
    assert client._sem._value >= 8


def test_role_budgets_cover_committee_roles():
    for role in ("technical_vision", "derivatives_flow", "news_macro", "risk_challenger", "chief_trader"):
        assert ROLE_MAX_OUTPUT_TOKENS[role] <= 2500
        assert ROLE_TIMEOUT_SECONDS[role] <= 55
    # Stage-1 parallel + challenger + chief worst case stays bounded.
    assert max(ROLE_TIMEOUT_SECONDS[r] for r in ("technical_vision", "derivatives_flow", "news_macro")) \
        + ROLE_TIMEOUT_SECONDS["risk_challenger"] + ROLE_TIMEOUT_SECONDS["chief_trader"] <= 130


def test_max_tokens_reaches_provider_payload():
    client = UnifiedLLMClient(budget_path="/tmp/test_budget_speed.json")
    captured = {}

    async def fake_compat(**kw):
        captured.update(kw)
        return '{"ok": true}', {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    client._call_openai_compat = fake_compat  # type: ignore[method-assign]
    route = AgentModelRoute(provider="deepseek", model="deepseek-flash")
    res = asyncio.run(client.call_json(_cfg(), route, "sys", "usr", role="derivatives_flow"))
    assert res["data"] == {"ok": True}
    assert captured["max_output_tokens"] == ROLE_MAX_OUTPUT_TOKENS["derivatives_flow"]


def test_per_call_timeout_fails_fast_not_150s():
    client = UnifiedLLMClient(budget_path="/tmp/test_budget_speed.json")

    async def slow_compat(**kw):
        await asyncio.sleep(5)
        return '{"ok": true}', {}

    client._call_openai_compat = slow_compat  # type: ignore[method-assign]
    route = AgentModelRoute(provider="deepseek", model="deepseek-v4-pro")
    t0 = time.perf_counter()
    with pytest.raises(LLMCallError):
        asyncio.run(client.call_json(_cfg(), route, "sys", "usr", role="chief_trader", timeout_seconds=0.05))
    # Primary + flash failover both time out quickly; no 150s httpx wait.
    assert time.perf_counter() - t0 < 2.0


def test_parallel_calls_actually_overlap():
    client = UnifiedLLMClient(budget_path="/tmp/test_budget_speed.json")
    active = 0
    peak = 0

    async def fake_compat(**kw):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.1)
        active -= 1
        return '{"ok": true}', {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    client._call_openai_compat = fake_compat  # type: ignore[method-assign]
    route = AgentModelRoute(provider="deepseek", model="deepseek-flash")

    async def run_all():
        await asyncio.gather(*(
            client.call_json(_cfg(), route, "sys", "usr", role="technical_vision") for _ in range(8)
        ))

    t0 = time.perf_counter()
    asyncio.run(run_all())
    assert peak >= 8
    assert time.perf_counter() - t0 < 0.5  # serial would be 0.8s, sem=2 would be 0.4s+
