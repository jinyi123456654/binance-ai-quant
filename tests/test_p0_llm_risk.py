"""P0/P1 LLM-guardrail + risk-engine fail-closed tests (mocks only, no network)."""

from __future__ import annotations

import asyncio
import json

import pytest

from backend.config import AgentModelRoute, AppSettings, LLMConfig
from backend.trading.risk_engine import (
    MAX_MARGIN_PCT_EQUITY,
    MIN_ENTRY_CONFIDENCE,
    RiskEngine,
)

ACC = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
GOOD = {
    "action": "OPEN_LONG",
    "symbol": "SOLUSDT",
    "order_type": "MARKET",
    "selected_strategy": "TREND_PULLBACK",
    "market_regime": "TRENDING_UP",
    "entry_price": 100.0,
    "stop_loss": 98.0,
    "take_profit_1": 104.0,
    "take_profit_2": 108.0,
    "confidence": 80,
}


def audit(decision, settings=None, equity=10000.0, **kw):
    return RiskEngine().audit_decision(
        settings or AppSettings(), decision, ACC, equity, equity, [], [], 100.0, 1.5, **kw
    , data_source="binance_fapi")


# ---------------------------------------------------------------- P0-3 veto defaults
def test_veto_schema_defaults_are_fail_closed():
    from backend.agents.schemas import ChallengerReportSchema, NewsReportSchema

    assert ChallengerReportSchema().overall_risk_level == "EXTREME"
    assert ChallengerReportSchema.model_validate({}).overall_risk_level == "EXTREME"
    assert ChallengerReportSchema.model_validate({"overall_risk_level": "garbage"}).overall_risk_level == "EXTREME"
    assert ChallengerReportSchema.model_validate({"overall_risk_level": "LOW"}).overall_risk_level == "LOW"

    assert NewsReportSchema().macro_regime == "HIGH_RISK"
    assert NewsReportSchema.model_validate({}).macro_regime == "HIGH_RISK"
    assert NewsReportSchema.model_validate({"macro_regime": "whatever"}).macro_regime == "HIGH_RISK"
    assert NewsReportSchema.model_validate({"macro_regime": "NORMAL"}).macro_regime == "NORMAL"


def test_degraded_veto_agents_block_entry_and_force_veto_levels():
    from backend.agents.committee import apply_degraded_veto, collect_degraded_roles

    news = {"macro_regime": "NORMAL", "degraded": True, "parse_error": True}
    challenger = {"overall_risk_level": "LOW", "degraded": True}
    roles = collect_degraded_roles({}, {}, news, challenger, {"action": "OPEN_LONG"})
    assert set(roles) == {"news_macro", "risk_challenger"}
    assert news["macro_regime"] == "HIGH_RISK"
    assert challenger["overall_risk_level"] == "EXTREME"

    decision, blocked = apply_degraded_veto(
        {"action": "OPEN_LONG", "symbol": "SOLUSDT", "confidence": 90, "reasoning": "go"}, roles
    )
    assert blocked is True
    assert decision["action"] == "HOLD" and decision["confidence"] == 0
    assert decision["veto_blocked"] is True and decision["degraded_roles"] == roles

    # Risk-reducing close is not blocked by degraded agents.
    decision, blocked = apply_degraded_veto({"action": "CLOSE_POSITION", "symbol": "SOLUSDT"}, roles)
    assert blocked is False and decision["action"] == "CLOSE_POSITION"

    # No degradation -> untouched.
    decision, blocked = apply_degraded_veto({"action": "OPEN_LONG", "confidence": 80}, [])
    assert blocked is False and decision["action"] == "OPEN_LONG"


def test_llm_garbage_challenger_and_news_degrade_to_veto(tmp_path):
    from backend.agents.llm_client import UnifiedLLMClient
    from backend.agents.schemas import ChallengerReportSchema, NewsReportSchema

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "budget.json")
        cfg = LLMConfig(gemini_api_key="fake-gemini-key")

        async def garbage(**_kw):
            return "NOT JSON AT ALL", {"total_tokens": 5}

        client._call_gemini = garbage
        route = AgentModelRoute(provider="gemini", model="gemini-2.5-flash")
        res = await client.call_json(cfg, route, "sys", "usr", response_schema=ChallengerReportSchema, role="risk_challenger")
        assert res["data"]["degraded"] is True and res["data"]["overall_risk_level"] == "EXTREME"
        res = await client.call_json(cfg, route, "sys", "usr", response_schema=NewsReportSchema, role="news_macro")
        assert res["data"]["degraded"] is True and res["data"]["macro_regime"] == "HIGH_RISK"
        await client.close()

    asyncio.run(_run())


# ---------------------------------------------------------------- confidence gate
def test_confidence_gate():
    assert MIN_ENTRY_CONFIDENCE == 60
    assert audit(GOOD).approved is True
    assert audit(dict(GOOD, confidence=60)).approved is True

    low = audit(dict(GOOD, confidence=59))
    assert low.approved is False and "confidence" in low.rejection_reason

    # Missing confidence on committee path (veto/whitelist params present) -> reject.
    no_conf = {k: v for k, v in GOOD.items() if k != "confidence"}
    res = audit(no_conf, challenger_risk_level="LOW", news_macro_regime="NORMAL", allowed_symbols=["SOLUSDT"])
    assert res.approved is False and "confidence" in res.rejection_reason
    # Missing/None/garbage confidence with committee stamp -> reject.
    assert audit(dict(no_conf, decision_source="committee")).approved is False
    assert audit(dict(GOOD, confidence=None, decision_source="committee")).approved is False
    assert audit(dict(GOOD, confidence="high", decision_source="committee")).approved is False
    # Present-but-low confidence is rejected on every path, markers or not.
    assert audit(dict(GOOD, confidence=10)).approved is False

    # Explicit indicator-direct path without LLM confidence is the one exemption...
    ind = dict(no_conf, selected_strategy="SFP_LIQUIDITY_SWEEP", indicator_direct=True)
    assert audit(ind).approved is True
    # ...but not when it arrives through the committee path.
    assert audit(ind, challenger_risk_level="LOW").approved is False
    # Indicator score present but < 60 is still gated (engine passes final_score).
    assert audit(dict(ind, confidence=55)).approved is False


# ---------------------------------------------------------------- guardian / review schemas
def test_guardian_and_review_schemas_fail_closed():
    from backend.agents.schemas import GuardianReportSchema, ReviewCoachSchema

    rep = GuardianReportSchema.model_validate(
        {"market_pulse": "x", "decisions": [{"symbol": "ethusdt", "action": "PANIC_SELL", "confidence": 99}]}
    )
    assert rep.decisions[0].action == "HOLD"  # garbage action never becomes a close
    assert GuardianReportSchema.model_validate({"decisions": "garbage"}).decisions == []
    assert GuardianReportSchema().decisions == []

    review = ReviewCoachSchema.model_validate({"actionable_rule": 123, "tags": "nope"})
    assert review.tags == []
    assert ReviewCoachSchema().actionable_rule == ""  # no fabricated rule


def _guardian_with_fake_client(fake_data):
    from backend.agents.position_guard import PositionGuardian

    class FakeClient:
        async def call_json(self, cfg, route, sys_p, user_p, **kw):
            assert kw.get("role") == "position_guardian"
            # guardian spend counts toward budget accounting (0 = uncapped, still passed)
            assert kw.get("daily_token_budget") is not None
            return {"data": fake_data, "provider": "fake", "model": "fake", "usage": {"total_tokens": 7}}

    return PositionGuardian(market=None, client=FakeClient())


def _guard_inspection():
    snap = {"tf_5m": {"price": 100.0}, "tf_15m": {}, "tf_1h": {}, "funding_rate_pct": None}
    return {"btc_5m": {}, "snapshots": {"ETHUSDT": snap}, "anomalies": {}}


_GUARD_POS = [{
    "symbol": "ETHUSDT", "side": "LONG", "entry_price": 100.0, "stop_loss": 95.0,
    "tp1_price": 105.0, "tp2_price": 110.0, "leverage": 3.0,
}]


def test_guardian_degraded_output_holds_everything():
    guard = _guardian_with_fake_client(
        {"market_pulse": "x", "decisions": [{"symbol": "ETHUSDT", "action": "CLOSE_NOW", "confidence": 99}],
         "degraded": True, "parse_error": True}
    )
    out = asyncio.run(guard.evaluate_with_ai(AppSettings(), _GUARD_POS, _guard_inspection()))
    assert out["degraded"] is True
    assert [d["action"] for d in out["decisions"]] == ["HOLD"]


def test_guardian_weak_or_disallowed_destructive_actions_downgraded():
    # FLIP with conf < 80 -> HOLD; CLOSE_NOW with conf < 60 -> HOLD.
    for dec in (
        {"symbol": "ETHUSDT", "action": "FLIP_REVERSE", "confidence": 70,
         "reverse_stop_loss": 105.0, "reverse_tp1": 95.0, "reverse_tp2": 90.0},
        {"symbol": "ETHUSDT", "action": "CLOSE_NOW", "confidence": 40},
        {"symbol": "ETHUSDT", "action": "WHATEVER", "confidence": 99},
    ):
        guard = _guardian_with_fake_client({"market_pulse": "x", "decisions": [dec]})
        out = asyncio.run(guard.evaluate_with_ai(AppSettings(), _GUARD_POS, _guard_inspection()))
        assert out["decisions"][0]["action"] == "HOLD", dec

    # FLIP conf>=80 but allow_reverse=False (default) -> HOLD, not a close.
    guard = _guardian_with_fake_client({"market_pulse": "x", "decisions": [
        {"symbol": "ETHUSDT", "action": "FLIP_REVERSE", "confidence": 90,
         "reverse_stop_loss": 105.0, "reverse_tp1": 95.0, "reverse_tp2": 90.0}]})
    out = asyncio.run(guard.evaluate_with_ai(AppSettings(), _GUARD_POS, _guard_inspection()))
    assert out["decisions"][0]["action"] == "HOLD"

    # Legit CLOSE_NOW conf>=60 passes through.
    guard = _guardian_with_fake_client({"market_pulse": "x", "decisions": [
        {"symbol": "ETHUSDT", "action": "CLOSE_NOW", "confidence": 85, "reason": "BTC crash"}]})
    out = asyncio.run(guard.evaluate_with_ai(AppSettings(), _GUARD_POS, _guard_inspection()))
    assert out["decisions"][0]["action"] == "CLOSE_NOW"


def _review_with_fake_client(fake_data):
    from backend.agents.review_coach import PostTradeCoach

    class FakeMarket:
        async def get_klines(self, *a, **kw):
            raise RuntimeError("offline")

    class FakeClient:
        async def call_json(self, cfg, route, sys_p, user_p, **kw):
            assert kw.get("role") == "review_coach"
            return {"data": fake_data, "provider": "fake", "model": "fake", "usage": {"total_tokens": 3}}

    return PostTradeCoach(market=FakeMarket(), client=FakeClient())


_REVIEW_POS = {"symbol": "ETHUSDT", "side": "LONG", "entry_price": 100.0, "mark_price": 95.0,
               "leverage": 3.0, "margin_usdt": 100.0, "realized_pnl": -15.0}


def test_review_coach_garbage_injects_no_rule():
    coach = _review_with_fake_client({"degraded": True, "parse_error": True, "actionable_rule": "垃圾规则"})
    out = asyncio.run(coach.review_closed_position(AppSettings(), dict(_REVIEW_POS)))
    assert out["degraded"] is True and out["skip_lesson_update"] is True
    assert out["data"]["actionable_rule"] == ""
    assert "铁律(待多样本验证)" not in out["summary"]

    # Empty rule (valid JSON, no rule) also injects nothing.
    coach = _review_with_fake_client({"root_cause": "x", "actionable_rule": "  ", "tags": []})
    out = asyncio.run(coach.review_closed_position(AppSettings(), dict(_REVIEW_POS)))
    assert out["skip_lesson_update"] is True

    coach = _review_with_fake_client(
        {"root_cause": "追高", "mistake_or_risk": "止损窄",
         "actionable_rule": "1H CHOP>60 时禁止追突破", "tags": ["假突破"]})
    out = asyncio.run(coach.review_closed_position(AppSettings(), dict(_REVIEW_POS)))
    assert out["degraded"] is False and out["skip_lesson_update"] is False
    assert "1H CHOP>60" in out["summary"]


# ---------------------------------------------------------------- token budget persistence
def test_token_budget_persists_across_restarts_and_covers_guardian(tmp_path):
    from backend.agents.llm_client import DailyTokenBudgetStore, LLMCallError, UnifiedLLMClient

    path = tmp_path / "data" / "token_budget.json"
    store = DailyTokenBudgetStore(path)
    store.record({"prompt_tokens": 60, "completion_tokens": 40, "total_tokens": 100}, role="position_guardian")
    # New instance == process restart: usage survives.
    assert DailyTokenBudgetStore(path).used_today() == 100
    assert DailyTokenBudgetStore(path).snapshot()["by_role"]["position_guardian"] == 100
    with pytest.raises(LLMCallError):
        DailyTokenBudgetStore(path).check(100, role="chief_trader")

    # Corrupt ledger fails closed instead of resetting to zero.
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LLMCallError):
        DailyTokenBudgetStore(path).used_today()

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "b2.json")
        cfg = LLMConfig(deepseek_api_key="fake-ds-key")
        route = AgentModelRoute(provider="deepseek", model="deepseek-chat")

        async def fake_ds(**_kw):
            return '{"ok": true}', {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

        client._call_openai_compat = fake_ds
        res = await client.call_json(cfg, route, "sys", "usr", role="position_guardian", daily_token_budget=20)
        assert res["daily_token_usage"]["by_role"]["position_guardian"] == 15
        # Next guardian call crosses the budget pre-check once usage >= budget.
        await client.call_json(cfg, route, "sys", "usr", role="position_guardian", daily_token_budget=1000)
        with pytest.raises(LLMCallError, match="Token"):
            await client.call_json(cfg, route, "sys", "usr", role="position_guardian", daily_token_budget=30)
        await client.close()

    asyncio.run(_run())


# ---------------------------------------------------------------- model validation wiring
def test_validate_models_missing_key_and_ensure_caching(tmp_path):
    from backend.agents.llm_client import LLMCallError, UnifiedLLMClient

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "budget.json")
        calls = {"n": 0}

        class Resp:
            status_code = 200
            text = ""

            def json(self):
                return {"models": [{"name": "models/gemini-2.5-flash"}, {"name": "models/gemini-2.5-flash-lite"}]}

        async def fake_get(url, **_kw):
            calls["n"] += 1
            return Resp()

        client._client.get = fake_get
        cfg = LLMConfig(gemini_api_key="fake-gemini-key")  # default routes: all gemini
        await client.ensure_models_validated(cfg)
        await client.ensure_models_validated(cfg)  # cached, no second network round
        assert calls["n"] == 1

        # Route to a provider without a key -> invalid, loudly.
        bad = LLMConfig(
            gemini_api_key="fake-gemini-key",
            routes={"chief_trader": AgentModelRoute(provider="deepseek", model="deepseek-chat")},
        )
        with pytest.raises(LLMCallError, match="缺少"):
            await client.ensure_models_validated(bad)
        await client.close()

    asyncio.run(_run())


def test_missing_key_never_silently_switches_provider(tmp_path):
    from backend.agents.llm_client import LLMCallError, UnifiedLLMClient

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "budget.json")
        called = []

        async def fake_gemini(**kw):
            called.append(kw["model"])
            return '{"ok": true}', {"total_tokens": 1}

        client._call_gemini = fake_gemini
        # DeepSeek route, only Gemini key configured: must raise, not fall back.
        cfg = LLMConfig(gemini_api_key="fake-gemini-key")
        with pytest.raises(LLMCallError, match="拒绝静默切换"):
            await client.call_json(
                cfg, AgentModelRoute(provider="deepseek", model="deepseek-chat"), "sys", "usr"
            )
        assert called == []
        await client.close()

    asyncio.run(_run())


# ---------------------------------------------------------------- vision fallback honesty
def test_vision_fallback_strips_chart_claims(tmp_path):
    import asyncio as _asyncio

    from backend.agents.llm_client import UnifiedLLMClient
    from backend.agents.prompts import TECHNICAL_VISION_SYSTEM, build_technical_user_prompt
    from backend.agents.schemas import TechnicalReportSchema

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "budget.json")
        cfg = LLMConfig(gemini_api_key="fake-g", deepseek_api_key="fake-d", vision_enabled=True)
        captured = {}

        async def fake_timeout(**_kw):
            raise _asyncio.TimeoutError()

        async def fake_ds(**kw):
            captured.update(kw)
            return json.dumps({"symbol": "BTCUSDT", "bias": "NEUTRAL", "tech_score": 50}), {"total_tokens": 9}

        client._call_gemini = fake_timeout
        client._call_openai_compat = fake_ds
        user_prompt = build_technical_user_prompt("BTCUSDT", {}, {}, {}, has_image=True)
        assert "已附上" in user_prompt  # sanity: original claims a chart
        res = await client.call_json(
            cfg,
            AgentModelRoute(provider="gemini", model="gemini-2.5-flash"),
            TECHNICAL_VISION_SYSTEM,
            user_prompt,
            image_b64="ZmFrZQ==",
            response_schema=TechnicalReportSchema,
            role="technical_vision",
        )
        assert res["vision_degraded"] is True and res["provider"] == "deepseek"
        for text in (captured["system_prompt"], captured["user_prompt"]):
            assert "已附上" not in text
            assert "你将同时看到" not in text
            assert "无图决策" in text
        await client.close()

    asyncio.run(_run())


# ---------------------------------------------------------------- risk: TP cap + margin cap
def test_tp2_distance_cap_prevents_rr_gaming():
    settings = AppSettings()
    settings.risk.tp1_close_ratio = 0.9  # TP2 leg is only 10% of exit
    # TP1 barely above entry, TP2 pushed to the moon: uncapped RR would be huge.
    gaming = dict(GOOD, take_profit_1=101.0, take_profit_2=1000.0)
    res = audit(gaming, settings=settings)
    assert res.approved is False and "盈亏比" in res.rejection_reason
    assert any(c["name"] == "TP距离封顶" for c in res.checks)

    # Legit TP2 within 5R still approved with unchanged RR math.
    ok = audit(GOOD)  # TP1 2R, TP2 4R, weighted 3R
    assert ok.approved is True and ok.sized_order["rr_ratio"] == 3.0


def test_risk_based_margin_cap():
    settings = AppSettings()  # conservative: 1.5% risk, 3x max leverage, risk_based
    assert settings.risk.position_sizing_mode == "risk_based"
    # Tight 0.5% SL: raw sizing wants ~83% of equity as margin at 3x.
    dec = dict(GOOD, stop_loss=99.5, take_profit_1=102.0, take_profit_2=104.0)
    res = RiskEngine().audit_decision(settings, dec, {"daily_start_equity": 1000.0},
                                      1000.0, 1000.0, [], [], 100.0, 0.4, data_source="binance_fapi")
    assert res.approved is True
    assert res.sized_order["margin_usdt"] <= 1000.0 * MAX_MARGIN_PCT_EQUITY / 100.0 + 0.01
    assert any(c["name"] == "单笔保证金上限" for c in res.checks)


# ---------------------------------------------------------------- retired DeepSeek model names
def test_retired_deepseek_models_migrated_on_load(tmp_path):
    """deepseek-chat/reasoner retired 2026-07-24; saved settings migrate to live IDs."""
    from backend.config import ConfigManager

    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "llm": {"routes": {
            "technical_vision": {"provider": "deepseek", "model": "deepseek-chat"},
            "chief_trader": {"provider": "deepseek", "model": "deepseek-reasoner"},
            "news_macro": {"provider": "gemini", "model": "gemini-2.5-flash-lite"},
        }},
    }), encoding="utf-8")
    mgr = ConfigManager(path=path)
    routes = mgr.settings.llm.routes
    assert routes["technical_vision"].model == "deepseek-flash"
    assert routes["chief_trader"].model == "deepseek-v4-pro"
    assert routes["news_macro"].model == "gemini-2.5-flash-lite"  # untouched
    assert list(tmp_path.glob("settings.json.bak-*"))  # backup written


def test_validate_deepseek_live_model_names(tmp_path):
    from backend.agents.llm_client import LLMCallError, UnifiedLLMClient

    async def _run():
        client = UnifiedLLMClient(budget_path=tmp_path / "budget.json")

        class Resp:
            status_code = 200
            text = ""

            def json(self):
                return {"data": [{"id": "deepseek-flash"}, {"id": "deepseek-v4-pro"}]}

        async def fake_get(url, **_kw):
            return Resp()

        client._client.get = fake_get
        cfg = LLMConfig(
            deepseek_api_key="sk-test",
            routes={
                "technical_vision": AgentModelRoute(provider="deepseek", model="deepseek-flash"),
                "chief_trader": AgentModelRoute(provider="deepseek", model="deepseek-v4-pro"),
            },
        )
        result = await client.validate_configured_models(cfg)
        assert result["ok"] is True

        # Retired name still fails closed, and the error lists available models.
        bad = LLMConfig(
            deepseek_api_key="sk-test",
            routes={"chief_trader": AgentModelRoute(provider="deepseek", model="deepseek-reasoner")},
        )
        with pytest.raises(LLMCallError, match="deepseek-flash"):
            await client.validate_configured_models(bad)
        await client.close()

    asyncio.run(_run())
