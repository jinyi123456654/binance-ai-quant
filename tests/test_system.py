"""Comprehensive automated test suite for RiskEngine, PaperBroker, Indicators, Charts, and FastAPI."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import AppSettings, ConfigManager, RISK_PRESETS
from backend.database import Database
from backend.market.binance_data import generate_synthetic_klines
from backend.market.chart_gen import render_dual_kline_chart
from backend.market.indicators import detect_support_resistance, summarize_timeframe
from backend.trading.paper_broker import PaperBroker
from backend.trading.risk_engine import RiskEngine


def test_indicators_and_support_resistance():
    df = generate_synthetic_klines("BTCUSDT", interval="1h", limit=120)
    summary = summarize_timeframe(df, "1h")
    assert summary["price"] > 0
    assert 0 <= summary["rsi14"] <= 100
    assert summary["atr14"] > 0
    assert len(summary["supports"]) >= 1
    assert len(summary["resistances"]) >= 1
    assert summary["nearest_support"] < summary["price"] < summary["nearest_resistance"]


def test_dual_kline_chart_generation(tmp_path: Path):
    df4 = generate_synthetic_klines("SOLUSDT", interval="4h", limit=80)
    df1 = generate_synthetic_klines("SOLUSDT", interval="1h", limit=90)
    res = render_dual_kline_chart(
        "SOLUSDT",
        df4,
        df1,
        meta={"change_pct": 4.2, "funding_rate_pct": 0.012},
        open_position={"entry_price": float(df1["Close"].iloc[-1]), "stop_loss": float(df1["Close"].iloc[-1]) * 0.97, "tp1_price": float(df1["Close"].iloc[-1]) * 1.04},
        output_dir=tmp_path,
    )
    chart_file = Path(res["file_path"])
    assert chart_file.exists()
    assert chart_file.stat().st_size > 20_000
    assert len(res["base64_png"]) > 10_000


def test_risk_engine_position_sizing_and_guardrails():
    re = RiskEngine()
    settings = AppSettings()  # Default is aggressive preset: 3% risk, 10x max leverage, min RR 1.5
    acc = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}

    # 1. Valid LONG decision -> approved with exact risk-based sizing
    good_decision = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "selected_strategy": "TREND_PULLBACK",
        "market_regime": "TRENDING_UP",
        "entry_price": 200.0,
        "stop_loss": 196.0,  # 2% SL
        "take_profit_1": 206.0,  # +3%
        "take_profit_2": 212.0,  # +6% -> weighted TP = 209 (+4.5%) -> RR = 2.25
    }
    audit = re.audit_decision(
        settings=settings,
        decision=good_decision,
        account_state=acc,
        equity=10000.0,
        available_balance=10000.0,
        open_positions=[],
        pending_orders=[],
        current_price=200.0,
        atr_1h=2.5,
    )
    assert audit.approved is True
    assert audit.sized_order is not None
    assert audit.sized_order["rr_ratio"] == 2.25
    assert audit.sized_order["leverage"] <= 10.0
    # Risk ~ 3% of 10,000 = $300
    assert 250.0 <= audit.sized_order["risk_usdt"] <= 315.0

    # 2. Poor Risk-Reward (< 1.5) -> rejected
    bad_rr = dict(good_decision, take_profit_1=202.0, take_profit_2=203.0)
    audit_bad_rr = re.audit_decision(settings, bad_rr, acc, 10000.0, 10000.0, [], [], 200.0, 2.5)
    assert audit_bad_rr.approved is False
    assert "盈亏比" in audit_bad_rr.rejection_reason

    # 3. Broken geometry (SL above entry on LONG) -> rejected
    bad_geo = dict(good_decision, stop_loss=205.0)
    audit_bad_geo = re.audit_decision(settings, bad_geo, acc, 10000.0, 10000.0, [], [], 200.0, 2.5)
    assert audit_bad_geo.approved is False
    assert "点位逻辑错误" in audit_bad_geo.rejection_reason

    # 4. Daily loss circuit breaker triggered (equity dropped 8.5% >= 8%) -> rejected
    audit_dd = re.audit_decision(settings, good_decision, acc, 9150.0, 9150.0, [], [], 200.0, 2.5)
    assert audit_dd.approved is False
    assert "熔断" in audit_dd.rejection_reason

    # 5. Macro blackout window active -> rejected
    audit_macro = re.audit_decision(
        settings, good_decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5, macro_blackout={"active": True}
    )
    assert audit_macro.approved is False
    assert "宏观" in audit_macro.rejection_reason

    # 6. Same-direction exposure limit (>10% total risk on LONG) -> rejected
    existing_longs = [
        {"symbol": "BTCUSDT", "side": "LONG", "risk_usdt": 400.0},
        {"symbol": "ETHUSDT", "side": "LONG", "risk_usdt": 400.0},
    ]
    audit_exp = re.audit_decision(settings, good_decision, acc, 10000.0, 10000.0, existing_longs, [], 200.0, 2.5)
    assert audit_exp.approved is False
    assert "同方向" in audit_exp.rejection_reason


def test_paper_broker_full_lifecycle_tp1_breakeven_and_tp2(tmp_path: Path):
    async def _run():
        test_db = Database(tmp_path / "test_paper.db")
        await test_db.init()
        broker = PaperBroker(test_db)
        settings = AppSettings()
        await test_db.ensure_account("paper", 10000.0)

        # Place LIMIT buy order below current price
        order = {
            "action": "OPEN_LONG",
            "symbol": "ETHUSDT",
            "side": "LONG",
            "order_type": "LIMIT",
            "strategy": "SR_REVERSAL",
            "regime": "RANGING",
            "entry_price": 3000.0,
            "stop_loss": 2940.0,
            "tp1_price": 3090.0,
            "tp2_price": 3180.0,
            "quantity": 2.0,
            "notional_usdt": 6000.0,
            "margin_usdt": 1500.0,
            "leverage": 4.0,
            "risk_usdt": 120.0,
            "rr_ratio": 2.25,
        }
        res = await broker.execute_order(settings, order, current_price=3030.0)
        assert res["status"] == "pending_limit"
        assert len(await test_db.get_pending_orders("paper")) == 1

        # Price dips to 2995 -> Limit order fills!
        ev_fill = await broker.process_market_ticks(settings, {"ETHUSDT": 2995.0})
        assert any(e["type"] == "order_filled" for e in ev_fill)
        open_pos = await test_db.get_open_positions("paper")
        assert len(open_pos) == 1
        assert open_pos[0]["entry_price"] == 3000.0

        # Price rises to 3095 -> Hits TP1 -> closes 50% and moves SL to breakeven (>3000)
        ev_tp1 = await broker.process_market_ticks(settings, {"ETHUSDT": 3095.0})
        assert any(e["type"] == "tp1_partial" for e in ev_tp1)
        pos_after_tp1 = (await test_db.get_open_positions("paper"))[0]
        assert pos_after_tp1["tp1_hit"] == 1
        assert pos_after_tp1["breakeven_moved"] == 1
        assert pos_after_tp1["stop_loss"] > 3000.0
        assert pos_after_tp1["remaining_qty"] == pytest.approx(1.0, rel=1e-3)

        # Price surges to 3185 -> Hits TP2 -> full close & profitable trade lesson recorded
        ev_tp2 = await broker.process_market_ticks(settings, {"ETHUSDT": 3185.0})
        assert any(e["type"] == "position_closed" for e in ev_tp2)
        assert len(await test_db.get_open_positions("paper")) == 0
        acc = await broker.get_account_summary(settings)
        assert acc["wallet_balance"] > 10250.0  # ~+$270 gross minus tiny maker fees
        lessons = await test_db.get_recent_lessons("paper")
        assert len(lessons) == 1
        assert lessons[0]["outcome"] == "WIN"

    asyncio.run(_run())


def test_config_manager_presets_and_secret_masking(tmp_path: Path):
    cm = ConfigManager(tmp_path / "settings.json")
    assert cm.settings.risk.preset == "aggressive"
    assert cm.settings.risk.max_leverage == 10.0
    assert cm.settings.llm.profile == "gemini_only"
    assert cm.settings.llm.vision_enabled is True

    # Save a key and verify masking & preservation on subsequent non-secret update
    cm.update({"llm": {"gemini_api_key": "AIzaSyTestSecretKey12345678"}})
    pub = cm.get_public_dict()
    assert pub["llm"]["gemini_api_key_configured"] is True
    assert "****" in pub["llm"]["gemini_api_key"]
    assert "TestSecret" not in pub["llm"]["gemini_api_key"]

    # Switch preset to conservative then back to extreme
    cm.update({"risk": {"preset": "conservative"}})
    assert cm.settings.risk.max_leverage == 3.0
    assert cm.settings.llm.gemini_api_key == "AIzaSyTestSecretKey12345678"

    cm.update({"risk": {"preset": "extreme"}})
    assert cm.settings.risk.max_leverage == 15.0


def test_fastapi_endpoints_smoke():
    from backend.app import app

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_dash = client.get("/api/dashboard")
        assert r_dash.status_code == 200
        body = r_dash.json()
        assert "account" in body
        assert "settings" in body
        assert body["settings"]["llm"]["profile"] == "gemini_only"

        r_pause = client.post("/api/actions/pause", json={"paused": True})
        assert r_pause.status_code == 200
        assert r_pause.json()["paused"] is True

        r_resume = client.post("/api/actions/pause", json={"paused": False})
        assert r_resume.status_code == 200
        assert r_resume.json()["paused"] is False


def test_llm_cross_provider_failover():
    import httpx
    from backend.agents.llm_client import UnifiedLLMClient
    from backend.config import AgentModelRoute, LLMConfig

    async def _run():
        client = UnifiedLLMClient()
        cfg = LLMConfig(gemini_api_key="AIzaFake", deepseek_api_key="sk-fake", vision_enabled=True)
        route = AgentModelRoute(provider="gemini", model="gemini-3.8-flash")
        called = []

        async def fake_gemini(**kwargs):
            called.append(("gemini", kwargs["model"]))
            raise httpx.ReadTimeout("")  # Blank message timeout just like real httpx

        async def fake_openai(**kwargs):
            called.append(("deepseek", kwargs["model"]))
            return '{"ok": true, "source": "deepseek_backup"}', {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

        client._call_gemini = fake_gemini
        client._call_openai_compat = fake_openai
        res = await client.call_json(cfg, route, "sys", "usr", image_b64="ZmFrZQ==")
        assert res["provider"] == "deepseek"
        assert res["data"]["source"] == "deepseek_backup"
        assert any(p == "gemini" for p, _ in called)
        await client.close()

    asyncio.run(_run())


def test_live_telemetry_http_and_websocket():
    from backend.app import app
    from backend.live_state import live_hub

    with TestClient(app) as client:
        r_live = client.get("/api/live-status")
        assert r_live.status_code == 200
        snap = r_live.json()
        assert snap["phase"] == "MONITORING"
        assert set(snap["nodes"].keys()) == {
            "radar",
            "technical_vision",
            "derivatives_flow",
            "news_macro",
            "risk_challenger",
            "chief_trader",
            "risk_executor",
        }

        live_hub.set_node(
            "technical_vision",
            "working",
            "正在看图分析 BTCUSDT",
            detail="4H+1H 双周期",
            log_level="INFO",
        )
        with client.websocket_connect("/ws/live") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "snapshot"
            assert msg["payload"]["nodes"]["technical_vision"]["status"] == "working"
            assert "BTCUSDT" in msg["payload"]["nodes"]["technical_vision"]["task"]
            assert len(msg["payload"]["telemetry"]) >= 1

        # Reset node back to idle after test
        live_hub.set_node("technical_vision", "idle", "待命中 · 准备渲染 K 线视觉图")


def test_risk_engine_fixed_margin_20x_10pct_and_anti_liquidation():
    re = RiskEngine()
    settings = AppSettings()
    settings.risk.position_sizing_mode = "fixed_margin"
    settings.risk.fixed_margin_pct = 10.0
    settings.risk.fixed_leverage = 20.0
    settings.risk.max_same_dir_risk_pct = 20.0
    settings.risk.min_rr_ratio = 1.5

    acc = {"daily_start_equity": 105.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}

    # 1. Normal 2% SL on $105 equity -> margin = $10.50, leverage = 20x, notional = $210
    dec = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "selected_strategy": "TREND_PULLBACK",
        "market_regime": "TRENDING_UP",
        "entry_price": 100.0,
        "stop_loss": 98.0,  # 2% SL
        "take_profit_1": 103.5,
        "take_profit_2": 106.0,
    }
    audit = re.audit_decision(settings, dec, acc, 105.0, 105.0, [], [], 100.0, 1.2)
    assert audit.approved is True
    assert audit.sized_order is not None
    assert audit.sized_order["leverage"] == 20.0
    assert audit.sized_order["margin_usdt"] == pytest.approx(10.5, rel=1e-2)
    assert audit.sized_order["notional_usdt"] == pytest.approx(210.0, rel=1e-2)
    assert 4.0 <= audit.sized_order["risk_usdt"] <= 5.0

    # 2. Slightly wide 4.5% SL at 20x (near ~4.5% liquidation) -> auto-tightened to 3.9% safely before liquidation
    wide_near = dict(dec, stop_loss=95.5, take_profit_1=106.0, take_profit_2=109.0)
    audit_clamped = re.audit_decision(settings, wide_near, acc, 105.0, 105.0, [], [], 100.0, 1.2)
    assert audit_clamped.approved is True
    assert audit_clamped.sized_order is not None
    assert audit_clamped.sized_order["stop_loss"] == pytest.approx(96.1, rel=1e-3)

    # 3. Way-too-wide 8.0% SL at 20x -> rejected cleanly
    too_wide = dict(dec, stop_loss=92.0, take_profit_1=114.0, take_profit_2=120.0)
    audit_rej = re.audit_decision(settings, too_wide, acc, 105.0, 105.0, [], [], 100.0, 1.2)
    assert audit_rej.approved is False
    assert "防爆仓" in audit_rej.rejection_reason




