"""Offline regression tests for the technical analyst and the Flash/Pro route."""
import asyncio
import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.agents import committee as cm
from backend.agents.llm_client import UnifiedLLMClient, LLMCallError
from backend.agents.schemas import TechnicalReportSchema
from backend.config import AgentModelRoute, AppSettings


def report(sym="ETHUSDT", **overrides):
    data = dict(symbol=sym, bias="NEUTRAL", detected_regime="RANGING", setup_type="CHOP_AVOID",
                chart_pattern="整理", structure_4h="盘整", structure_1h="窄幅", key_support=99.1,
                key_resistance=101.2, ideal_entry_zone="暂无", invalidation_price=98,
                tech_score=48, summary="观察区间边缘")
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


@pytest.mark.parametrize("raw,finish,error", [
    ("   ", "stop", "空白"), (report(), "length", "截断"), ('{"symbol":', "stop", "JSON 格式"),
    ("{}", "stop", "缺少字段"), ("[]", "stop", "有效"), (report("XRPUSDT"), "stop", "币种"),
    (report(tech_score="NaN"), "stop", "越界"), (report(tech_score=1000), "stop", "整数"),
    (report(bias="unknown"), "stop", "方向"), (report(summary="  "), "stop", "不能为空"),
    (report().replace("{", '{"symbol":"ETHUSDT",'), "stop", "重复"),
])
def test_invalid_report_is_not_neutral(raw, finish, error):
    with pytest.raises(ValueError, match=error):
        TechnicalReportSchema.read_report(raw, "ETHUSDT", finish)


def test_fenced_report_and_zero_score():
    raw = "\ufeff```JSON\n" + report(tech_score=0) + "\n```"
    assert TechnicalReportSchema.read_report(raw, "ETHUSDT", "STOP")["tech_score"] == 0


def settings():
    cfg = AppSettings()
    cfg.llm.deepseek_api_key = "test"
    cfg.llm.vision_enabled = True
    for name in cfg.llm.routes:
        cfg.llm.routes[name] = AgentModelRoute(
            provider="deepseek", model="deepseek-v4-pro" if name == "chief_trader" else "deepseek-flash"
        )
    return cfg


def reply(body, finish="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": body}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    })


@pytest.mark.parametrize("second_valid", [True, False])
def test_only_failed_symbol_retries_and_veto_is_preserved(tmp_path, monkeypatch, second_valid):
    async def run():
        cfg = settings()
        client = UnifiedLLMClient(tmp_path / "tokens.json")
        client.ensure_models_validated = AsyncMock()
        counts = Counter()
        chief = []
        other = []

        async def post(url, **kw):
            payload = kw["json"]
            content = payload["messages"][1]["content"]
            if isinstance(content, list):
                text = content[0]["text"]
                symbol = json.loads(text.split("\n")[0])["symbol"]
                counts[symbol] += 1
                assert payload["model"] == "deepseek-flash"
                assert payload["thinking"] == {"type": "disabled"}
                assert payload["response_format"] == {"type": "json_object"}
                assert content[1]["image_url"]["url"] == "data:image/png;base64,YWJj"
                if symbol == "ETHUSDT":
                    if counts[symbol] == 1:
                        return reply("   ")
                    assert "格式纠错重试" in text
                    if not second_valid:
                        return reply(report(symbol), "length")
                return reply(report(symbol))
            if payload["model"] == "deepseek-v4-pro":
                chief.append(payload)
                return reply('{"action":"OPEN_LONG","symbol":"ETHUSDT","confidence":85}')
            other.append(payload)
            return reply('{"macro_regime":"NORMAL","overall_risk_level":"LOW"}')

        client._client.post = post
        market = SimpleNamespace(
            get_klines=AsyncMock(return_value=SimpleNamespace(attrs={"data_source":"binance_fapi"})),
            get_derivatives_metrics=AsyncMock(return_value={"source":"binance_fapi"}),
        )
        news = SimpleNamespace(fetch_news=AsyncMock(return_value={}))
        monkeypatch.setattr(cm, "summarize_timeframe", lambda *_: dict(
            price=100, atr14=1, atr_pct=1, supports=[99], resistances=[101], rsi14=50, ema_alignment="flat"))
        monkeypatch.setattr(cm, "render_dual_kline_chart", lambda *_: dict(web_url="/chart", base64_png="YWJj"))
        monkeypatch.setattr(cm.live_hub, "nodes", {k: dict(v) for k, v in cm.live_hub.nodes.items()})
        monkeypatch.setattr(cm.live_hub, "phase", "MONITORING")
        monkeypatch.setattr(cm.live_hub, "active_symbols", [])
        try:
            out = await cm.TradingCommittee(market, news, client).convene(
                cfg, [{"symbol": s} for s in ("ETHUSDT", "BNBUSDT", "XRPUSDT")], {}, {}, [], [], [])
            assert counts == {"ETHUSDT": 2, "BNBUSDT": 1, "XRPUSDT": 1}
            assert len(chief) == 1 and chief[0]["reasoning_effort"] == "low"
            assert len(other) == 5 and all("thinking" not in p for p in other)
            assert out["token_usage"]["total_tokens"] == 100
            assert client.daily_token_usage()["total_tokens"] == 100
            eth = out["technical_reports"]["ETHUSDT"]
            assert eth["image_sent"] and "空白" in eth["retry_reason"]
            assert eth["model_used"] == "deepseek/deepseek-flash"
            if second_valid:
                assert eth["tech_score"] == 48 and not out["degraded_roles"]
                assert not out["veto_blocked"]
            else:
                assert "截断" in eth["validation_error"] and "tech_score" not in eth
                assert out["chief_decision"]["action"] == "HOLD" and out["veto_blocked"]
                assert "technical_vision" in out["degraded_roles"]
        finally:
            await client.close()

    asyncio.run(run())


def test_budget_and_disabled_vision(tmp_path):
    async def run():
        cfg = settings().llm
        cfg.vision_enabled = False
        client = UnifiedLLMClient(tmp_path / "tokens.json")
        client._client.post = AsyncMock(return_value=reply("  "))
        try:
            with pytest.raises(LLMCallError, match="消耗已达上限"):
                await client.call_json(cfg, cfg.routes["technical_vision"], "sys", "usr",
                                       role="technical_vision", response_schema=TechnicalReportSchema,
                                       expected_symbol="ETHUSDT", daily_token_budget=10, image_b64="YWJj")
            assert client._client.post.await_count == 1
            assert client.daily_token_usage()["total_tokens"] == 10
            payload = client._client.post.call_args.kwargs["json"]
            assert isinstance(payload["messages"][1]["content"], str)
        finally:
            await client.close()

    asyncio.run(run())
