"""Offline tests of the DeepSeek chief's request, time budget and timeout display."""
import asyncio
import json
import time

import httpx
import pytest

from backend.agents import llm_client as llm
from backend.agents.prompts import build_chief_user_prompt
from backend.config import AgentModelRoute, ConfigManager, LLMConfig
from backend.database import Database
from backend.live_state import live_hub
from backend.trading.engine import TradingEngine


def test_old_settings_use_balanced_but_allow_opt_out(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"llm":{"profile":"custom"}}', encoding="utf-8")
    manager = ConfigManager(path)
    assert manager.settings.llm.deepseek_chief_mode == "balanced"
    manager.update({"llm": {"deepseek_chief_mode": "default"}})
    assert ConfigManager(path).settings.llm.deepseek_chief_mode == "default"


@pytest.mark.parametrize("provider,model,role,mode,thinking,effort", [
    ("deepseek", "deepseek-v4-pro", "chief_trader", "balanced", "enabled", "low"),
    ("deepseek", "deepseek-flash", "chief_trader", "fast", "disabled", None),
    ("deepseek", "deepseek-v4-pro", "chief_trader", "default", None, None),
    ("deepseek", "deepseek-flash", "risk_challenger", "fast", None, None),
    ("openrouter", "deepseek/deepseek-v4-pro", "chief_trader", "balanced", None, None),
])
def test_thinking_is_scoped_to_direct_chief(tmp_path, provider, model, role, mode, thinking, effort):
    async def run():
        cfg = LLMConfig(deepseek_api_key="mock", openrouter_api_key="mock", deepseek_chief_mode=mode)
        route = AgentModelRoute(provider=provider, model=model)
        client = llm.UnifiedLLMClient(tmp_path / "usage.json")
        captured = []

        async def post(url, **kwargs):
            captured.append(kwargs["json"])
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"action":"HOLD"}'}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 12},
            })

        client._client.post = post
        try:
            out = await client.call_json(cfg, route, "sys", "usr", role=role)
            assert out["data"]["action"] == "HOLD"
            assert len(captured) == 1
            payload = captured[0]
            assert payload["model"] == model
            assert payload.get("thinking", {}).get("type") == thinking
            assert payload.get("reasoning_effort") == effort
            assert payload["response_format"]["type"] == "json_object"
        finally:
            await client.close()

    asyncio.run(run())


def test_chief_prompt_compaction_is_lossless():
    args = ({"ABCUSDT": {"current_price": 0.02}}, {"ABCUSDT": {"score": 60}}, {},
            {"macro_regime": "HIGH_RISK"}, {"overall_risk_level": "EXTREME"},
            {"equity": 100}, [], [], [], {"min_rr_ratio": 2.5})
    old = build_chief_user_prompt(*args)
    new = build_chief_user_prompt(*args, compact=True)
    assert json.loads(old) == json.loads(new)
    assert len(new) < len(old)


def test_screenshot_time_split():
    assert llm._pro_primary_budget(59, 55) == 41
    assert llm._pro_primary_budget(90, 55) == 55
    assert llm._pro_primary_budget(36, 55) == 24
    assert llm._pro_primary_budget(14, 55) == 14
    assert llm._pro_primary_budget(-1, 55) == 0


def test_pro_timeout_moves_to_flash_sequentially(tmp_path, monkeypatch):
    async def run():
        client = llm.UnifiedLLMClient(tmp_path / "usage.json")
        route = AgentModelRoute(provider="deepseek", model="deepseek-v4-pro")
        cfg = LLMConfig(deepseek_api_key="mock")
        calls, reports = [], []
        cancelled = asyncio.Event()

        async def fake(**kw):
            calls.append(kw["model"])
            if kw["model"] == "deepseek-v4-pro":
                try:
                    await asyncio.sleep(5)
                finally:
                    cancelled.set()
            assert cancelled.is_set()
            return '{"action":"HOLD"}', {"total_tokens": 10}

        monkeypatch.setattr(llm, "_pro_primary_budget", lambda *args: 0.04)
        client._call_openai_compat = fake
        try:
            out = await client.call_json(
                cfg, route, "sys", "usr", role="chief_trader",
                committee_deadline=time.perf_counter() + 1,
                on_attempt=lambda *args: reports.append(args),
            )
            assert calls == ["deepseek-v4-pro", "deepseek-flash"]
            assert out["model"] == "deepseek-flash"
            assert [r[1] for r in reports] == ["主模型", "备用"]
            assert 0 < reports[0][2] <= 0.04
            assert 0 < reports[1][2] < 1
        finally:
            await client.close()

    asyncio.run(run())


def test_full_cycle_timeout_displays_hold_and_exits_working_state(tmp_path, monkeypatch):
    async def run():
        cm = ConfigManager(tmp_path / "settings.json")
        cm.update({"trading": {"indicator_engine_enabled": False, "mode": "paper"}})
        monkeypatch.setattr(cm.settings.trading, "committee_timeout_seconds", 0.05)
        db = Database(tmp_path / "speed.db")
        await db.init()
        engine = TradingEngine(cfg_mgr=cm, database=db)

        async def radar():
            return {"universe_size": 100, "btc_price": 1, "btc_change_24h": 0,
                    "top_candidates": [], "all_scores": [], "data_source": "binance_fapi"}

        async def slow(**kwargs):
            live_hub.set_phase("COMMITTEE")
            live_hub.set_node("chief_trader", "working", "waiting on model")
            await asyncio.sleep(5)

        monkeypatch.setattr(engine, "run_radar_scan", radar)
        monkeypatch.setattr(engine.committee, "convene", slow)
        monkeypatch.setattr(engine.committee.client, "daily_token_usage", lambda: {})
        monkeypatch.setattr(live_hub, "nodes", {k: dict(v) for k, v in live_hub.nodes.items()})
        try:
            res = await engine.run_full_cycle()
            assert res["committee"]["action"] == "HOLD"
            assert res["session_id"] is None
            assert "已超时" in res["summary"] and "未启动" not in res["summary"]
            assert live_hub.phase == "MONITORING"
            assert live_hub.nodes["chief_trader"]["status"] == "error"
            assert any("已超时" in e["message"] for e in await db.get_events(limit=10))
        finally:
            await engine.stop()

    asyncio.run(run())
