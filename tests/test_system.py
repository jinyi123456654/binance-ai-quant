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
    from backend.config import RiskConfig

    re = RiskEngine()
    settings = AppSettings(risk=RiskConfig(**RISK_PRESETS["aggressive"]))  # Explicit aggressive preset: 3% risk, 10x max leverage, min RR 1.5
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
    data_source="binance_fapi")
    assert audit.approved is True
    assert audit.sized_order is not None
    assert audit.sized_order["rr_ratio"] == 2.25
    assert audit.sized_order["leverage"] <= 10.0
    # Risk ~ 3% of 10,000 = $300
    assert 250.0 <= audit.sized_order["risk_usdt"] <= 315.0

    # 2. Poor Risk-Reward (< 1.5) -> rejected
    bad_rr = dict(good_decision, take_profit_1=202.0, take_profit_2=203.0)
    audit_bad_rr = re.audit_decision(settings, bad_rr, acc, 10000.0, 10000.0, [], [], 200.0, 2.5, data_source="binance_fapi")
    assert audit_bad_rr.approved is False
    assert "盈亏比" in audit_bad_rr.rejection_reason

    # 3. Broken geometry (SL above entry on LONG) -> rejected
    bad_geo = dict(good_decision, stop_loss=205.0)
    audit_bad_geo = re.audit_decision(settings, bad_geo, acc, 10000.0, 10000.0, [], [], 200.0, 2.5, data_source="binance_fapi")
    assert audit_bad_geo.approved is False
    assert "点位逻辑错误" in audit_bad_geo.rejection_reason

    # 4. Daily loss circuit breaker triggered (equity dropped 8.5% >= 8%) -> rejected
    audit_dd = re.audit_decision(settings, good_decision, acc, 9150.0, 9150.0, [], [], 200.0, 2.5, data_source="binance_fapi")
    assert audit_dd.approved is False
    assert "熔断" in audit_dd.rejection_reason

    # 5. Macro blackout window active -> rejected
    audit_macro = re.audit_decision(
        settings, good_decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5, macro_blackout={"active": True}
    , data_source="binance_fapi")
    assert audit_macro.approved is False
    assert "宏观" in audit_macro.rejection_reason

    # 6. Same-direction exposure limit (>10% total risk on LONG) -> rejected
    existing_longs = [
        {"symbol": "BTCUSDT", "side": "LONG", "risk_usdt": 400.0},
        {"symbol": "ETHUSDT", "side": "LONG", "risk_usdt": 400.0},
    ]
    audit_exp = re.audit_decision(settings, good_decision, acc, 10000.0, 10000.0, existing_longs, [], 200.0, 2.5, data_source="binance_fapi")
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
    assert cm.settings.risk.preset == "conservative"
    assert cm.settings.risk.max_leverage == 3.0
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
    settings.risk.risk_per_trade_pct = 8.0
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
    audit = re.audit_decision(settings, dec, acc, 105.0, 105.0, [], [], 100.0, 1.2, data_source="binance_fapi")
    assert audit.approved is True
    assert audit.sized_order is not None
    assert audit.sized_order["leverage"] == 20.0
    assert audit.sized_order["margin_usdt"] == pytest.approx(10.5, rel=1e-2)
    assert audit.sized_order["notional_usdt"] == pytest.approx(210.0, rel=1e-2)
    assert 4.0 <= audit.sized_order["risk_usdt"] <= 5.0

    # 2. Wide 4.5% SL at 20x (> 3.9% max_safe_sl_pct) -> strictly rejected (no silent auto-clamping)
    wide_near = dict(dec, stop_loss=95.5, take_profit_1=106.0, take_profit_2=109.0)
    audit_clamped = re.audit_decision(settings, wide_near, acc, 105.0, 105.0, [], [], 100.0, 1.2, data_source="binance_fapi")
    assert audit_clamped.approved is False
    assert "防爆仓" in audit_clamped.rejection_reason

    # 3. Way-too-wide 8.0% SL at 20x -> rejected cleanly
    too_wide = dict(dec, stop_loss=92.0, take_profit_1=114.0, take_profit_2=120.0)
    audit_rej = re.audit_decision(settings, too_wide, acc, 105.0, 105.0, [], [], 100.0, 1.2, data_source="binance_fapi")
    assert audit_rej.approved is False
    assert "防爆仓" in audit_rej.rejection_reason


def test_position_guardian_anomaly_tighten_close_and_reverse(tmp_path: Path):
    from backend.agents.position_guard import detect_position_anomaly
    from backend.config import ConfigManager
    from backend.trading.engine import TradingEngine

    # 1. Verify 1m anomaly detector triggers on BTC shock / 5m volume breakdown
    pos_sample = {"symbol": "SOLUSDT", "side": "LONG", "entry_price": 100.0, "stop_loss": 97.0, "leverage": 20.0}
    tf5 = {"price": 98.2, "ema20": 99.5, "vol_ratio": 2.3, "rsi14": 35.0}
    tf15 = {"price": 98.2, "ema20": 99.8, "macd_hist": -0.2, "vol_ratio": 1.9}
    btc5 = {"recent_bar_change_pct": -0.85}
    trig, alerts = detect_position_anomaly(pos_sample, tf5, tf15, btc5)
    assert trig is True
    assert len(alerts) >= 2

    # 2. Verify end-to-end PositionGuardian TIGHTEN_SL & FLIP_REVERSE (with 10% x 20x fixed_margin)
    async def _run():
        from backend.market.binance_data import BinanceMarketClient

        cm = ConfigManager(tmp_path / "guard_settings.json")
        cm.update(
            {
                "trading": {
                    "mode": "paper",
                    "position_guard_enabled": True,
                    "position_guard_interval_minutes": 5,
                    "position_guard_allow_reverse": True,
                },
                "risk": {
                    "preset": "custom",
                    "position_sizing_mode": "fixed_margin",
                    "fixed_margin_pct": 10.0,
                    "fixed_leverage": 20.0,
                    "risk_per_trade_pct": 8.0,
                    "max_same_dir_risk_pct": 25.0,
                    "min_rr_ratio": 1.5,
                    # Isolate guardian mechanics from extreme-vol leverage cap.
                    "vol_leverage_cap_enabled": False,
                },
            }
        )
        test_db = Database(tmp_path / "guard.db")
        await test_db.init()
        await test_db.ensure_account("paper", 1000.0)
        eng = TradingEngine(cfg_mgr=cm, database=test_db, market=BinanceMarketClient())

        # Open a paper LONG position on ETHUSDT @ 3000
        await eng.paper_broker.execute_order(
            cm.settings,
            {
                "action": "OPEN_LONG",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "TREND_PULLBACK",
                "regime": "TRENDING_UP",
                "entry_price": 3000.0,
                "stop_loss": 2910.0,
                "tp1_price": 3100.0,
                "tp2_price": 3200.0,
                "quantity": 0.66,
                "notional_usdt": 2000.0,
                "margin_usdt": 100.0,
                "leverage": 20.0,
                "risk_usdt": 60.0,
                "rr_ratio": 1.8,
            },
            current_price=3000.0,
        )

        # Mock inspection & AI guardian
        async def fake_inspect(open_positions):
            return {
                "btc_5m": {"price": 50000.0, "recent_bar_change_pct": -0.9},
                "snapshots": {
                    "ETHUSDT": {
                        "data_source": "binance_fapi",
                        "tf_5m": {"price": 3040.0, "ema20": 3020.0, "vol_ratio": 1.2, "rsi14": 60.0},
                        "tf_15m": {"price": 3040.0, "ema20": 3010.0, "macd_hist": 0.1, "vol_ratio": 1.1},
                        "tf_1h": {"price": 3040.0, "atr14": 25.0, "ema_alignment": "BULL", "rsi14": 58.0, "nearest_support": 2980.0, "nearest_resistance": 3120.0},
                    }
                },
                "anomalies": {"ETHUSDT": ["测试异动"]},
                "any_anomaly": True,
            }

        eng.position_guard.inspect_positions = fake_inspect

        async def fake_btc_guard():
            return {"bear_shock": False, "bull_shock": False, "strong_bear_impulse": False, "summary": "BTC 正常偏弱，允许反手空"}

        eng._compute_btc_guard_context = fake_btc_guard

        # Case A: TIGHTEN_SL tightens stop-loss from 2910 -> 3005 (profit lock!)
        async def fake_ai_tighten(settings, open_positions, inspection):
            return {
                "market_pulse": "短线动能衰减，锁盈保护",
                "decisions": [{"symbol": "ETHUSDT", "action": "TIGHTEN_SL", "confidence": 85, "new_stop_loss": 3005.0, "reason": "上移止损锁利润"}],
                "model": "mock/guard",
                "latency_ms": 120,
            }

        eng.position_guard.evaluate_with_ai = fake_ai_tighten
        res_t = await eng.run_position_guard(force=True)
        assert res_t["actions"][0]["action"] == "TIGHTEN_SL"
        pos_after = (await test_db.get_open_positions("paper"))[0]
        assert pos_after["stop_loss"] == pytest.approx(3005.0)

        # Case B: FLIP_REVERSE closes LONG and opens SHORT via 10% x 20x RiskEngine
        async def fake_ai_flip(settings, open_positions, inspection):
            return {
                "market_pulse": "5m 放量破位反转向空",
                "decisions": [
                    {
                        "symbol": "ETHUSDT",
                        "action": "FLIP_REVERSE",
                        "confidence": 88,
                        "reverse_stop_loss": 3100.0,  # ~2% above 3040
                        "reverse_tp1": 2960.0,
                        "reverse_tp2": 2900.0,
                        "reason": "BTC 急跌叠加 5m 放量跌破，果断平多反手做空",
                    }
                ],
                "model": "mock/guard",
                "latency_ms": 130,
            }

        eng.position_guard.evaluate_with_ai = fake_ai_flip
        res_f = await eng.run_position_guard(force=True)
        assert res_f["actions"][0]["action"] == "FLIP_REVERSE"
        open_now = await test_db.get_open_positions("paper")
        assert len(open_now) == 1
        assert open_now[0]["side"] == "SHORT"
        assert open_now[0]["leverage"] == 20.0
        assert open_now[0]["strategy"] == "GUARD_REVERSE"
        await eng.stop()

    asyncio.run(_run())


def test_runaway_limit_order_auto_cancel(tmp_path: Path):
    async def _run():
        test_db = Database(tmp_path / "runaway.db")
        await test_db.init()
        broker = PaperBroker(test_db)
        settings = AppSettings()
        await test_db.ensure_account("paper", 1000.0)

        # Resting LONG limit at 0.3315 with TP1 at 0.3415
        res = await broker.execute_order(
            settings,
            {
                "action": "OPEN_LONG",
                "symbol": "AEROUSDT",
                "side": "LONG",
                "order_type": "LIMIT",
                "strategy": "TREND_PULLBACK",
                "regime": "TRENDING_UP",
                "entry_price": 0.3315,
                "stop_loss": 0.3265,
                "tp1_price": 0.3415,
                "tp2_price": 0.3550,
                "quantity": 600.0,
                "notional_usdt": 198.9,
                "margin_usdt": 9.95,
                "leverage": 20.0,
                "risk_usdt": 3.0,
                "rr_ratio": 2.5,
            },
            current_price=0.3340,
        )
        assert res["status"] == "pending_limit"

        # Price surges to 0.3400 (>= 80% of 0.3315 -> 0.3415 = 0.3395) -> auto-cancelled!
        evs = await broker.process_market_ticks(settings, {"AEROUSDT": 0.3400})
        assert any(e["type"] == "order_runaway_cancelled" for e in evs)
        assert len(await test_db.get_pending_orders("paper")) == 0
        # Subsequent crash back to 0.3310 will NOT catch the falling knife
        evs2 = await broker.process_market_ticks(settings, {"AEROUSDT": 0.3310})
        assert len(await test_db.get_open_positions("paper")) == 0

    asyncio.run(_run())


def test_post_trade_review_coach_enriches_lesson(tmp_path: Path):
    from backend.config import ConfigManager
    from backend.trading.engine import TradingEngine

    async def _run():
        cm = ConfigManager(tmp_path / "coach_settings.json")
        cm.update({"llm": {"gemini_api_key": "AIzaFakeKey"}})
        test_db = Database(tmp_path / "coach.db")
        await test_db.init()
        await test_db.ensure_account("paper", 1000.0)
        eng = TradingEngine(cfg_mgr=cm, database=test_db)

        # Save an original committee session to verify coach reads original thesis + challenger warning
        sid = await test_db.save_committee_session(
            {
                "mode": "paper",
                "trigger_type": "manual",
                "candidate_symbols": ["SOLUSDT"],
                "chosen_symbol": "SOLUSDT",
                "market_regime": "TRENDING_UP",
                "selected_strategy": "BREAKOUT_MOMENTUM",
                "action": "OPEN_LONG",
                "confidence": 78,
                "chart_paths": {},
                "technical_reports": {},
                "derivatives_reports": {},
                "news_report": {},
                "challenger_report": {"overall_risk_level": "HIGH", "recommended_caution": "谨防高位假突破与BTC回落"},
                "chief_decision": {"reasoning": "1H 突破前高追多"},
                "risk_passed": True,
                "risk_audit": {},
                "execution_summary": "filled",
                "latency_ms": 100,
                "models_used": {},
                "token_usage": {},
            }
        )
        open_res = await eng.paper_broker.execute_order(
            cm.settings,
            {
                "action": "OPEN_LONG",
                "symbol": "SOLUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "BREAKOUT_MOMENTUM",
                "regime": "TRENDING_UP",
                "entry_price": 200.0,
                "stop_loss": 194.0,
                "tp1_price": 208.0,
                "tp2_price": 216.0,
                "quantity": 1.0,
                "notional_usdt": 200.0,
                "margin_usdt": 10.0,
                "leverage": 20.0,
                "risk_usdt": 6.0,
                "rr_ratio": 2.0,
            },
            current_price=200.0,
            decision_id=sid,
        )
        close_res = await eng.paper_broker.close_position(cm.settings, open_res["position_id"], 194.0, reason="触发硬止损")

        # Mock LLM call inside review_coach
        async def fake_call_json(cfg, route, sys_p, user_p):
            assert "谨防高位假突破" in user_p  # Confirmed challenger warning fed into coach!
            return {
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "data": {
                    "root_cause": "高位追突破叠加止损过窄被假突破洗损",
                    "what_worked": "硬止损严格执行避免了进一步爆仓",
                    "mistake_or_risk": "无视风险挑刺员对高位假突破的警告",
                    "actionable_rule": "挑战者报HIGH风险时禁止市价追突破，必须等1H回踩确认支撑再入场",
                    "tags": ["假突破", "高杠杆止损"],
                },
            }

        eng.review_coach.client.call_json = fake_call_json
        updated = await eng.run_post_trade_review(open_res["position_id"], close_res["lesson_id"])
        assert updated is not None
        assert "AI深度复盘" in updated["summary"]
        assert "下轮铁律" in updated["summary"]

        lessons = await test_db.get_recent_lessons("paper", limit=5)
        assert len(lessons) == 1
        assert "挑战者报HIGH风险时禁止市价追突破" in lessons[0]["lesson_summary"]
        await eng.stop()

    asyncio.run(_run())


def test_pro_trader_5_in_1_upgrade_pack(tmp_path: Path):
    from datetime import datetime, timezone
    from backend.trading.binance_broker import BinanceFuturesBroker

    re = RiskEngine()
    settings = AppSettings()
    settings.risk.position_sizing_mode = "fixed_margin"
    settings.risk.fixed_margin_pct = 10.0
    settings.risk.fixed_leverage = 20.0
    settings.risk.risk_per_trade_pct = 8.0
    settings.risk.max_same_dir_risk_pct = 25.0
    settings.risk.min_rr_ratio = 1.5
    acc = {"daily_start_equity": 105.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}

    base_dec = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "selected_strategy": "TREND_PULLBACK",
        "market_regime": "TRENDING_UP",
        "entry_price": 100.0,
        "stop_loss": 97.5,
        "take_profit_1": 104.0,
        "take_profit_2": 108.0,
    }

    # 1. BTC Extreme Trend Gate blocks altcoin LONG during BTC bear shock, allows SHORT
    a_btc = re.audit_decision(
        settings, base_dec, acc, 105.0, 105.0, [], [], 100.0, 1.5,
        btc_guard_context={"bear_shock": True, "bull_shock": False, "summary": "BTC 15m(-1.1%)/1H(-1.6%) 共振急跌"},
    data_source="binance_fapi")
    assert a_btc.approved is False
    assert "BTC" in a_btc.rejection_reason

    # 2. Per-symbol loss cooldown blocks re-entry on recently stopped coin
    a_cd = re.audit_decision(
        settings, base_dec, acc, 105.0, 105.0, [], [], 100.0, 1.5,
        symbol_cooldown_info={"active": True, "remaining_minutes": 180},
    data_source="binance_fapi")
    assert a_cd.approved is False
    assert "冷静锁" in a_cd.rejection_reason

    # 3. Funding rate crowding guard blocks LONG inside 10m pre-settlement window at +0.06%
    pre_settle = datetime(2026, 12, 9, 7, 55, tzinfo=timezone.utc)
    a_fr = re.audit_decision(
        settings, base_dec, acc, 105.0, 105.0, [], [], 100.0, 1.5,
        funding_rate_pct=0.06, now_utc=pre_settle,
    data_source="binance_fapi")
    assert a_fr.approved is False
    assert "费率" in a_fr.rejection_reason

    # 4. High-volatility wild coin (1H ATR = 3.8% >= 3.2%) auto-deleverages 20x -> 10x keeping 10% margin ($10.50)
    wild_dec = dict(base_dec, stop_loss=94.5, take_profit_1=108.5, take_profit_2=114.0)  # 5.5% SL safe under 10x!
    a_wild = re.audit_decision(settings, wild_dec, acc, 105.0, 105.0, [], [], 100.0, 3.8, data_source="binance_fapi")
    assert a_wild.approved is True
    assert a_wild.sized_order is not None
    assert a_wild.sized_order["leverage"] == 10.0
    assert a_wild.sized_order["margin_usdt"] == pytest.approx(10.5, rel=1e-2)
    assert a_wild.sized_order["notional_usdt"] == pytest.approx(105.0, rel=1e-2)

    # 5. Post-TP1 Trailing Stop + DB symbol loss cooldown + Binance Income API exact PnL reconciliation
    async def _run():
        test_db = Database(tmp_path / "pro5.db")
        await test_db.init()
        broker = PaperBroker(test_db)
        await test_db.ensure_account("paper", 1000.0)
        open_r = await broker.execute_order(
            settings,
            {
                "action": "OPEN_LONG",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "TREND_PULLBACK",
                "regime": "TRENDING_UP",
                "entry_price": 3000.0,
                "stop_loss": 2940.0,
                "tp1_price": 3060.0,
                "tp2_price": 3300.0,
                "quantity": 1.0,
                "notional_usdt": 3000.0,
                "margin_usdt": 150.0,
                "leverage": 20.0,
                "risk_usdt": 60.0,
                "rr_ratio": 2.5,
            },
            current_price=3000.0,
        )
        # Hit TP1 at 3065 -> moves SL to breakeven (~3003.6)
        await broker.process_market_ticks(settings, {"ETHUSDT": 3065.0})
        pos1 = (await test_db.get_open_positions("paper"))[0]
        assert pos1["tp1_hit"] == 1
        be_sl = pos1["stop_loss"]

        # Surge to 3220 (still below TP2 3300) with 15m ATR = 20 -> trail_dist = max(30, 38.64) = 38.64 -> new SL ~ 3181.36!
        evs_tr = await broker.process_market_ticks(settings, {"ETHUSDT": 3220.0}, atr_15m_map={"ETHUSDT": 20.0})
        assert any(e["type"] == "trailing_stop_moved" for e in evs_tr)
        pos2 = (await test_db.get_open_positions("paper"))[0]
        assert pos2["stop_loss"] > be_sl + 100.0

        # Test per-symbol loss cooldown DB query after a real stop-loss
        loss_r = await broker.execute_order(
            settings,
            {
                "action": "OPEN_LONG",
                "symbol": "XRPUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "BREAKOUT",
                "regime": "RANGING",
                "entry_price": 1.0,
                "stop_loss": 0.97,
                "tp1_price": 1.05,
                "tp2_price": 1.10,
                "quantity": 200.0,
                "notional_usdt": 200.0,
                "margin_usdt": 10.0,
                "leverage": 20.0,
                "risk_usdt": 6.0,
                "rr_ratio": 2.0,
            },
            current_price=1.0,
        )
        await broker.close_position(settings, loss_r["position_id"], 0.97, reason="硬止损触发(SL)")
        cd = await test_db.get_recent_symbol_loss("paper", "XRPUSDT", within_hours=4.0)
        assert cd is not None and cd["active"] is True

        # Test Binance Income API exact PnL/fee/funding reconciliation
        bn = BinanceFuturesBroker(test_db)

        class FakeEx:
            async def fapiPrivateGetIncome(self, params):
                return [
                    {"incomeType": "REALIZED_PNL", "income": "15.50"},
                    {"incomeType": "COMMISSION", "income": "-0.42"},
                    {"incomeType": "FUNDING_FEE", "income": "-0.18"},
                ]

        exact = await bn._fetch_exact_close_pnl(FakeEx(), "ETHUSDT", None)
        assert exact is not None
        assert exact["realized_pnl"] == pytest.approx(15.08, rel=1e-3)
        assert exact["fees_paid"] == pytest.approx(0.42, rel=1e-3)
        assert exact["funding_paid"] == pytest.approx(0.18, rel=1e-3)

    asyncio.run(_run())


def test_production_hardening_auth_naked_sl_live_cooldown_and_cleanup(tmp_path: Path):
    from backend.app import app
    from backend.config import config_manager
    from backend.trading.binance_broker import BinanceFuturesBroker
    from backend.trading.engine import TradingEngine

    # 1. Dashboard Password Lock middleware + cookie login + WebSocket protection
    orig_hash = config_manager.settings.security.dashboard_password_hash
    try:
        with TestClient(app) as client:
            # Set password via /api/auth/password
            r_set = client.post("/api/auth/password", json={"new_password": "quant-secret-2026"})
            assert r_set.status_code == 200
            assert r_set.json()["password_enabled"] is True

            # Unauthenticated client gets 401 on /api/dashboard
            with TestClient(app) as unauth:
                assert unauth.get("/api/health").status_code == 200
                assert unauth.get("/api/dashboard").status_code == 401
                # Wrong password rejected
                assert unauth.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
                # Correct password logs in and grants access
                assert unauth.post("/api/auth/login", json={"password": "quant-secret-2026"}).status_code == 200
                assert unauth.get("/api/dashboard").status_code == 200

            # Clear password cleanly (only allowed on localhost bind, P0-4)
            app.state.bind_host = "127.0.0.1"
            r_clr = client.post("/api/auth/password", json={"current_password": "quant-secret-2026", "new_password": ""})
            assert r_clr.status_code == 200
            assert r_clr.json()["password_enabled"] is False
    finally:
        config_manager.update({"security": {"dashboard_password_hash": orig_hash}})

    # 2. Live consecutive-loss cooldown + Zero-tolerance naked SL emergency close + chart cleanup
    async def _run():
        test_db = Database(tmp_path / "hardening.db")
        await test_db.init()
        bn = BinanceFuturesBroker(test_db)
        settings = AppSettings()
        settings.risk.max_consecutive_losses = 2
        settings.risk.cooldown_hours = 3.0

        await bn._record_live_loss_cooldown(settings, "live", -5.0, False)
        acc1 = await test_db.ensure_account("live", 100.0)
        assert acc1["consecutive_losses"] == 1
        assert acc1["cooldown_until"] is None

        note = await bn._record_live_loss_cooldown(settings, "live", -4.0, False)
        acc2 = await test_db.ensure_account("live", 100.0)
        assert acc2["consecutive_losses"] == 2
        assert acc2["cooldown_until"] is not None
        assert "冷静期" in note

        # Winning trade resets consecutive loss counter
        await bn._record_live_loss_cooldown(settings, "live", +12.0, False)
        acc3 = await test_db.ensure_account("live", 100.0)
        assert acc3["consecutive_losses"] == 0
        assert acc3["cooldown_until"] is None

        # Zero-tolerance naked SL failure immediately triggers emergency reduceOnly market close
        closed_emergency = []

        class FailingSLExchange:
            async def load_markets(self):
                return {}

            async def set_margin_mode(self, *a, **kw):
                pass

            async def set_leverage(self, *a, **kw):
                pass

            def amount_to_precision(self, sym, val):
                return str(round(val, 4))

            def price_to_precision(self, sym, val):
                return str(round(val, 4))

            async def fetch_ticker(self, sym):
                return {"last": 100.0}

            async def cancel_all_orders(self, sym):
                pass

            async def create_order(self, sym, otype, side, qty, price=None, params=None):
                if otype == "STOP_MARKET":
                    raise RuntimeError("Simulated Binance SL error")
                if params and params.get("reduceOnly"):
                    closed_emergency.append((sym, side, qty))
                return {"id": "ord1", "average": 100.0, "status": "closed"}

            async def close(self):
                pass

            async def fetch_positions(self, symbols=None):
                return []  # exchange confirms the simulated emergency exit

        bn._create_exchange = lambda s, m: FailingSLExchange()
        settings.trading.mode = "live"  # Must match the mocked execution mode.
        with pytest.raises(RuntimeError, match="裸奔"):
            await bn.execute_order(
                settings,
                "live",
                {
                    "action": "OPEN_LONG",
                    "symbol": "SOLUSDT",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "strategy": "TREND",
                    "regime": "UP",
                    "entry_price": 100.0,
                    "stop_loss": 97.0,
                    "tp1_price": 104.0,
                    "tp2_price": 108.0,
                    "quantity": 2.0,
                    "notional_usdt": 200.0,
                    "margin_usdt": 10.0,
                    "leverage": 20.0,
                    "risk_usdt": 6.0,
                    "rr_ratio": 2.0,
                },
            )
        assert len(closed_emergency) == 1
        assert closed_emergency[0][1] == "sell"

    asyncio.run(_run())


def test_risk_engine_rr_rounding_auto_calibration():
    re = RiskEngine()
    settings = AppSettings()
    settings.risk.position_sizing_mode = "fixed_margin"
    settings.risk.fixed_margin_pct = 10.0
    settings.risk.fixed_leverage = 20.0
    settings.risk.min_rr_ratio = 1.5
    acc = {"daily_start_equity": 108.97, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}

    # Reproduce exact #28 BTCUSDT case: Entry 50350, SL 48700, TP1 52100, TP2 53500 -> raw RR = 1.48:1 < 1.50:1
    btc_dec = {
        "action": "OPEN_LONG",
        "symbol": "BTCUSDT",
        "order_type": "LIMIT",
        "selected_strategy": "TREND_PULLBACK",
        "market_regime": "TRENDING_UP",
        "entry_price": 50350.0,
        "stop_loss": 48700.0,
        "take_profit_1": 52100.0,
        "take_profit_2": 53500.0,
    }
    audit = re.audit_decision(settings, btc_dec, acc, 108.97, 108.97, [], [], 50400.0, 350.0, data_source="binance_fapi")
    # Fail-closed P0 3.4: never silently push TP2 to force approval; reject RR < min_rr_ratio directly
    assert audit.approved is False
    assert "盈亏比不足" in audit.rejection_reason


def test_indicator_strategies_boll_macd_supertrend_and_direct_execution(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from backend.config import ConfigManager
    from backend.market.indicator_strategies import detect_indicator_signals, evaluate_binance_coin_intelligence
    from backend.market.indicators import summarize_timeframe
    from backend.trading.engine import TradingEngine

    def make_df(closes: list[float], lows=None, highs=None, opens=None, vols=None, taker_ratio: float = 0.62, end_shift_min: int = 15) -> pd.DataFrame:
        n = len(closes)
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=end_shift_min), periods=n, freq="15min", tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.003
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.997
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        df = pd.DataFrame(
            {
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": v,
                "quote_volume": v * c,
                "taker_buy_base": v * taker_ratio,
            },
            index=idx,
        )
        df.attrs["data_source"] = "binance_fapi"
        return df

    # 1. BOLL Deep Lower-Band Reversion (LONG) with strong lower wick + strong taker buy ratio
    boll_closes = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.6]
    boll_opens = boll_closes[:-1] + [94.4]
    boll_lows = [p * 0.997 for p in boll_closes[:-1]] + [92.8]
    boll_highs = [p * 1.003 for p in boll_closes[:-1]] + [94.9]
    df_boll_15m = make_df(boll_closes, lows=boll_lows, highs=boll_highs, opens=boll_opens, taker_ratio=0.64)
    df_boll_1h = make_df([100.0] * 48 + [98.5, 96.0], taker_ratio=0.58, end_shift_min=60)
    sigs_boll = detect_indicator_signals("SOLUSDT", df_boll_15m, df_boll_1h, df_4h=make_df([100.0] * 60, end_shift_min=240), enforce_freshness=False)
    assert any(s["strategy"] == "BOLL_EXTREME_REVERSION" and s["action"] == "OPEN_LONG" for s in sigs_boll)
    b_sig = next(s for s in sigs_boll if s["strategy"] == "BOLL_EXTREME_REVERSION")
    assert b_sig["taker_buy_pct"] >= 60.0
    assert b_sig["vwap"] > 0
    assert b_sig["stop_loss"] < b_sig["entry_price"] < b_sig["take_profit_1"] < b_sig["take_profit_2"]

    # Check summarize_timeframe exposes VWAP, KDJ, SuperTrend, and Taker Buy Ratio
    tf_sum = summarize_timeframe(df_boll_15m, "15m")
    for k in ("vwap", "kdj_k", "kdj_d", "kdj_j", "supertrend_dir", "taker_buy_pct"):
        assert k in tf_sum
    assert tf_sum["taker_buy_pct"] >= 60.0

    # 2. MACD Zero-Line Cross / Breakout (LONG) + SuperTrend Flip
    # Gentle decline to pull MACD slightly negative, then crisp volume breakout above EMA20 crossing 0-line
    wave = [100.0] * 25 + [99.8 - 0.12 * i for i in range(15)] + [98.2 + 0.16 * i for i in range(8)] + [99.8, 100.9]
    vols = [1000.0] * 48 + [1800.0, 2600.0]
    df_macd_15m = make_df(wave, vols=vols, taker_ratio=0.65)
    df_macd_1h = make_df([99.5 + 0.03 * i for i in range(50)], taker_ratio=0.55)
    sigs_wave = detect_indicator_signals("ETHUSDT", df_macd_15m, df_macd_1h, df_4h=make_df([100.0] * 60, end_shift_min=240), enforce_freshness=False)
    assert len(sigs_wave) >= 1
    assert any(
        s["strategy"] in ("MACD_ZERO_CROSS", "MACD_ZERO_BREAKOUT", "SUPERTREND_KDJ") and s["action"] == "OPEN_LONG"
        for s in sigs_wave
    )

    # 3. Binance Coin Intelligence Validator
    ok_low_vol, _, msg_low = evaluate_binance_coin_intelligence(
        b_sig, {"quote_volume_24h": 5_000_000, "circulating_ratio": 0.9}, {"funding_rate_pct": 0.01}
    )
    assert ok_low_vol is False and "成交额过低" in msg_low

    ok_crowded, _, msg_crowd = evaluate_binance_coin_intelligence(
        b_sig, {"quote_volume_24h": 200_000_000, "circulating_ratio": 0.9}, {"funding_rate_pct": 0.08}
    )
    assert ok_crowded is False and "拥挤" in msg_crowd

    ok_good, score_good, msg_good = evaluate_binance_coin_intelligence(
        b_sig,
        {"quote_volume_24h": 250_000_000, "circulating_ratio": 0.92},
        {"funding_rate_pct": -0.015, "oi_change_4h_pct": 4.2, "top_long_short_ratio": 1.1},
    )
    assert ok_good is True and score_good >= 80.0 and "负费率" in msg_good

    # 4. Full End-to-End Auto-Direct Execution via TradingEngine
    async def _run():
        cm = ConfigManager(tmp_path / "ind_settings.json")
        cm.update(
            {
                "trading": {
                    "mode": "paper",
                    "initial_paper_balance": 1000.0,
                    "indicator_engine_enabled": True,
                    "indicator_execution_mode": "auto_direct",
                },
                "risk": {
                    "position_sizing_mode": "fixed_margin",
                    "fixed_margin_pct": 10.0,
                    "fixed_leverage": 20.0,
                    "risk_per_trade_pct": 8.0,
                    "max_same_dir_risk_pct": 25.0,
                    "btc_trend_guard_enabled": False,
                    "macro_blackout_enabled": False,
                },
            }
        )
        test_db = Database(tmp_path / "ind.db")
        await test_db.init()
        await test_db.ensure_account("paper", 1000.0)
        await test_db.save_radar_scan(
            universe_size=1,
            btc_price=95000.0,
            btc_change_24h=0.8,
            top_candidates=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 260_000_000, "circulating_ratio": 0.9, "score": 88.0}],
            all_scores=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 260_000_000, "circulating_ratio": 0.9, "score": 88.0}],
        )

        eng = TradingEngine(cfg_mgr=cm, database=test_db)

        async def fake_get_klines(sym: str, interval: str = "1h", limit: int = 60):
            src = df_boll_15m if interval == "15m" else (df_boll_1h if interval == "1h" else make_df([100.0] * 60, end_shift_min=240))
            out = src.copy()
            step = {"15m": "15min", "1h": "1h", "4h": "4h"}[interval]
            out.index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(step), periods=len(out), freq=step, tz="UTC")
            out.attrs["data_source"] = "binance_fapi"
            return out

        async def fake_get_deriv(sym: str):
            return {"funding_rate_pct": -0.01, "oi_change_4h_pct": 3.5, "top_long_short_ratio": 1.05}

        eng.market.get_klines = fake_get_klines
        eng.market.get_derivatives_metrics = fake_get_deriv

        res = await eng.run_indicator_strategy_scan(force=True)
        assert res["status"] == "executed"
        assert res["risk_passed"] is True
        assert res["chosen_symbol"] == "SOLUSDT"
        assert res["action"] == "OPEN_LONG"

        positions = await test_db.get_open_positions("paper")
        assert len(positions) == 1
        assert positions[0]["symbol"] == "SOLUSDT"
        assert positions[0]["strategy"] == "BOLL_EXTREME_REVERSION"
        assert 95.0 <= float(positions[0]["margin_usdt"]) <= 105.0  # 10% of $1000

        sessions = await test_db.get_committee_sessions(limit=5)
        assert len(sessions) == 1
        assert sessions[0]["trigger_type"] == "indicator_direct"
        assert sessions[0]["token_usage"].get("total_tokens") == 0

        # 5. Unified 1-click run_full_cycle: Radar -> Indicator Direct executes immediately without duplicate LLM call
        await eng.paper_broker.close_position(cm.settings, positions[0]["id"], float(b_sig["entry_price"]), reason="test_reset")

        async def fake_run_radar():
            return {
                "universe_size": 1,
                "btc_price": 95000.0,
                "btc_change_24h": 0.8,
                "top_candidates": [{"symbol": "ETHUSDT", "base": "ETH", "quote_volume_24h": 300_000_000, "circulating_ratio": 1.0, "score": 90.0}],
                "all_scores": [{"symbol": "ETHUSDT", "base": "ETH", "quote_volume_24h": 300_000_000, "circulating_ratio": 1.0, "score": 90.0}],
            }

        eng.run_radar_scan = fake_run_radar
        full_res = await eng.run_full_cycle()
        assert full_res["status"] == "indicator_executed"
        assert full_res["stage"] == "indicator_direct"
        assert full_res["committee"] is None
        assert "全流程完成" in full_res["summary"]
        await eng.stop()

    asyncio.run(_run())


def test_scheme_c_smart_tiered_confluence_and_ai_handoff(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from backend.config import ConfigManager
    from backend.market.indicator_strategies import summarize_symbol_confluence
    from backend.trading.engine import TradingEngine

    # 1. Unit test confluence aggregator
    sig_boll = {
        "symbol": "SOLUSDT",
        "strategy": "BOLL_EXTREME_REVERSION",
        "strategy_cn": "BOLL 深度破下轨抄底",
        "market_regime": "RANGING",
        "action": "OPEN_LONG",
        "side": "LONG",
        "order_type": "MARKET",
        "entry_price": 100.0,
        "stop_loss": 97.5,
        "take_profit_1": 104.2,
        "take_profit_2": 108.0,
        "confidence": 82,
        "tag": "BOLL破下轨(-1.2%)",
        "reason": "破下轨企稳",
        "vwap": 101.0,
        "taker_buy_pct": 60.0,
    }
    # Same-family (MEAN_REVERSION) signals deduplicate to 1 (no artificial double-counting)
    sig_rsi = dict(sig_boll, strategy="RSI_WICK_REVERSAL", strategy_cn="RSI超卖放量针反转", confidence=84, tag="RSI超卖+针", reason="放量探底针")
    merged_same = summarize_symbol_confluence([sig_boll, sig_rsi])
    assert merged_same is not None and merged_same["confluence_count"] == 1

    # Distinct orthogonal families (MEAN_REVERSION + ORDERFLOW_REVERSAL) produce true 2-family confluence
    sig_sfp = dict(sig_boll, strategy="SFP_LIQUIDITY_SWEEP", strategy_cn="SFP扫荡反转", confidence=84, tag="Bull-SFP", reason="流动性扫荡收回")
    merged = summarize_symbol_confluence([sig_boll, sig_sfp])
    assert merged is not None
    assert merged["confluence_count"] == 2
    assert merged["confidence"] >= 87
    assert "2正交战法共振" in merged["strategy_cn"]

    # Equal opposite directions cancel out (whipsaw filter)
    sig_short = dict(sig_boll, action="OPEN_SHORT", side="SHORT", strategy="MACD_ZERO_CROSS", strategy_cn="MACD死叉")
    assert summarize_symbol_confluence([sig_boll, sig_short]) is None

    def make_df(closes: list[float], lows=None, highs=None, opens=None, vols=None, taker_ratio: float = 0.64) -> pd.DataFrame:
        n = len(closes)
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=15), periods=n, freq="15min", tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.002
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.998
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        df = pd.DataFrame(
            {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v, "quote_volume": v * c, "taker_buy_base": v * taker_ratio},
            index=idx,
        )
        df.attrs["data_source"] = "binance_fapi"
        return df

    # Single-strategy DF (BOLL deep break with normal 1.0x volume -> ONLY BOLL triggers, NOT RSI_WICK which needs vol >= 1.45x)
    closes_1 = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.5]
    opens_1 = closes_1[:-1] + [94.3]
    lows_1 = [p * 0.997 for p in closes_1[:-1]] + [93.4]
    highs_1 = [p * 1.003 for p in closes_1[:-1]] + [94.8]
    df_single_15m = make_df(closes_1, lows=lows_1, highs=highs_1, opens=opens_1, vols=[1000.0] * 50)
    df_1h = make_df([100.0] * 48 + [98.5, 96.0])

    # Dual-strategy DF (BOLL deep break + 2.2x high volume long lower pin -> BOTH BOLL + RSI_WICK trigger!)
    lows_2 = [p * 0.997 for p in closes_1[:-1]] + [91.5]
    highs_2 = [p * 1.003 for p in closes_1[:-1]] + [94.6]
    vols_2 = [1000.0] * 49 + [2400.0]
    df_dual_15m = make_df(closes_1, lows=lows_2, highs=highs_2, opens=opens_1, vols=vols_2)

    async def _run():
        cm = ConfigManager(tmp_path / "tier_settings.json")
        cm.update(
            {
                "trading": {
                    "mode": "paper",
                    "initial_paper_balance": 1000.0,
                    "indicator_engine_enabled": True,
                    "indicator_execution_mode": "smart_tiered",
                },
                "risk": {
                    "position_sizing_mode": "fixed_margin",
                    "fixed_margin_pct": 10.0,
                    "fixed_leverage": 20.0,
                    "risk_per_trade_pct": 8.0,
                    "max_same_dir_risk_pct": 25.0,
                    "btc_trend_guard_enabled": False,
                    "macro_blackout_enabled": False,
                },
            }
        )
        test_db = Database(tmp_path / "tier.db")
        await test_db.init()
        await test_db.ensure_account("paper", 1000.0)
        await test_db.save_radar_scan(
            universe_size=1,
            btc_price=95000.0,
            btc_change_24h=0.5,
            top_candidates=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 280_000_000, "circulating_ratio": 0.9, "score": 89.0, "signals": []}],
            all_scores=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 280_000_000, "circulating_ratio": 0.9, "score": 89.0, "signals": []}],
        )

        eng = TradingEngine(cfg_mgr=cm, database=test_db)
        ai_calls: list[dict] = []

        async def fake_deriv(sym: str):
            return {"funding_rate_pct": -0.01, "oi_change_4h_pct": 3.0, "top_long_short_ratio": 1.1}

        async def fake_committee(trigger_type: str = "manual", demo_mode: bool = False, precomputed_scan=None):
            ai_calls.append({"trigger_type": trigger_type, "top": precomputed_scan["top_candidates"][0]})
            return {"session_id": 99, "execution_summary": "AI复核通过并执行"}

        eng.market.get_derivatives_metrics = fake_deriv
        eng.run_committee_cycle = fake_committee

        # Case A: smart_tiered + ONLY 1 strategy -> MUST hand off to 5-Agent AI review (Tier 2), NOT blind-direct!
        async def fake_klines_single(sym: str, interval: str = "1h", limit: int = 60):
            src = df_single_15m if interval == "15m" else df_1h
            out = src.copy()
            step = {"15m": "15min", "1h": "1h", "4h": "4h"}[interval]
            out.index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(step), periods=len(out), freq=step, tz="UTC")
            out.attrs["data_source"] = "binance_fapi"
            return out

        eng.market.get_klines = fake_klines_single
        res_t2 = await eng.run_indicator_strategy_scan(force=True)
        assert res_t2["status"] == "delegated_to_ai"
        assert res_t2["tier"] == "tier2_single_ai_review"
        assert len(ai_calls) == 1
        assert ai_calls[0]["trigger_type"] == "indicator_tier2_ai"
        assert any("★指标触发:" in s for s in ai_calls[0]["top"]["signals"])

        # Case B: strict_confluence + ONLY 1 strategy -> returns no_confluence, zero AI calls
        cm.update({"trading": {"indicator_execution_mode": "strict_confluence"}})
        res_strict = await eng.run_indicator_strategy_scan(force=True)
        assert res_strict["status"] == "no_confluence"
        assert len(ai_calls) == 1  # unchanged

        # Case C: smart_tiered + 2 SAME-FAMILY strategies (BOLL + RSI_WICK, both MEAN_REVERSION) ->
        # 5.2 Orthogonal dedup collapses correlated triggers to 1, so it MUST still delegate to AI (no fake confluence)!
        cm.update({"trading": {"indicator_execution_mode": "smart_tiered"}})

        async def fake_klines_dual(sym: str, interval: str = "1h", limit: int = 60):
            src = df_dual_15m if interval == "15m" else df_1h
            out = src.copy()
            step = {"15m": "15min", "1h": "1h", "4h": "4h"}[interval]
            out.index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(step), periods=len(out), freq=step, tz="UTC")
            out.attrs["data_source"] = "binance_fapi"
            return out

        eng.market.get_klines = fake_klines_dual
        res_t1 = await eng.run_indicator_strategy_scan(force=True)
        assert res_t1["status"] == "delegated_to_ai"
        assert len(ai_calls) == 2
        await eng.stop()

    asyncio.run(_run())


def test_binance_algo_orphan_order_cleanup_and_high_winrate_filters(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from backend.market.indicator_strategies import detect_indicator_signals
    from backend.trading.binance_broker import BinanceFuturesBroker

    # Part 1: Verify Binance Algo order cancellation (trigger=True), Watchdog Algo SL dedup, and Global Orphan Sweeper
    async def _run():
        test_db = Database(tmp_path / "algo_orphan.db")
        await test_db.init()
        bn = BinanceFuturesBroker(test_db)
        settings = AppSettings()
        settings.trading.mode = "live"
        settings.trading.live_confirmed = True
        settings.trading.binance_api_key = "k"
        settings.trading.binance_api_secret = "s"

        cancelled_algo_syms: list[str] = []
        cancelled_reg_orders: list[tuple[str, str]] = []
        cancelled_single_algo: list[tuple[str, str]] = []
        created_orders: list[str] = []

        class FakeAlgoExchange:
            async def load_markets(self):
                return {}

            async def close(self):
                return None

            async def fetch_positions(self, symbols=None):
                # Only BTCUSDT is open; DOGEUSDT & XRPUSDT have ZERO position!
                return [{"contracts": 0.01, "side": "long", "markPrice": 95000.0, "unrealizedPnl": 5.0, "info": {"symbol": "BTCUSDT"}}]

            async def fetch_open_orders(self, sym, params=None):
                # Regular orders returns empty; Algo orders (trigger=True) returns TWO duplicate STOP_MARKET SLs on BTCUSDT!
                if params and params.get("trigger"):
                    return [
                        {"id": "algo_sl_old", "side": "sell", "type": "stop_market", "timestamp": 1000, "info": {"algoId": "algo_sl_old", "orderType": "STOP_MARKET"}},
                        {"id": "algo_sl_new", "side": "sell", "type": "stop_market", "timestamp": 2000, "info": {"algoId": "algo_sl_new", "orderType": "STOP_MARKET"}},
                    ]
                return []

            async def cancel_order(self, oid, sym, params=None):
                if params and params.get("trigger"):
                    cancelled_single_algo.append((oid, sym))
                    return {"id": oid}
                raise RuntimeError("not a regular order")

            async def create_order(self, sym, otype, *args, **kwargs):
                created_orders.append(f"{sym}:{otype}")
                return {"id": "unexpected"}

            async def fapiPrivateGetOpenAlgoOrders(self, params):
                # DOGEUSDT has 2 hanging TP/SL Algo orders despite 0 position; BTCUSDT has active position (MUST NOT touch!)
                return [
                    {"symbol": "DOGEUSDT", "algoId": 101, "orderType": "TAKE_PROFIT_MARKET"},
                    {"symbol": "DOGEUSDT", "algoId": 102, "orderType": "STOP_MARKET"},
                    {"symbol": "BTCUSDT", "algoId": 201, "orderType": "STOP_MARKET"},
                ]

            async def fapiPrivateDeleteAlgoOpenOrders(self, params):
                cancelled_algo_syms.append(params["symbol"])
                return {"code": 200}

            async def fapiPrivateGetOpenOrders(self, params):
                # XRPUSDT has a hanging reduceOnly exit + a user manual entry LIMIT (non-reduceOnly, MUST NOT touch!)
                return [
                    {"symbol": "XRPUSDT", "orderId": "reg_exit_1", "reduceOnly": True, "type": "LIMIT"},
                    {"symbol": "ADAUSDT", "orderId": "manual_buy_1", "reduceOnly": False, "closePosition": False, "type": "LIMIT"},
                ]

            async def fapiPrivateDeleteOrder(self, params):
                cancelled_reg_orders.append((params["symbol"], str(params["orderId"])))
                return {"orderId": params["orderId"]}

        bn._create_exchange = lambda s, m: FakeAlgoExchange()
        res = await bn.cleanup_orphan_orders(settings, "live")
        assert cancelled_algo_syms == ["DOGEUSDT"]  # Cleaned closed DOGEUSDT Algo orders, kept open BTCUSDT!
        assert cancelled_reg_orders == [("XRPUSDT", "reg_exit_1")]  # Cleaned reduceOnly exit, preserved manual ADAUSDT limit!
        assert cancelled_single_algo == [("algo_sl_old", "BTC/USDT:USDT")]  # Deduplicated old duplicate SL on BTCUSDT!
        assert created_orders == []  # Never created spurious SL orders!
        assert res["cleaned_count"] == 4  # 2 DOGE algo + 1 XRP reduceOnly + 1 BTC duplicate SL

    asyncio.run(_run())

    # Part 2: Verify High-Win-Rate Anti-Falling-Knife (1H strong bear) & CVD active-seller filters
    idx = pd.date_range("2026-12-01", periods=50, freq="15min", tz="UTC")
    boll_c = np.array([100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.6])
    df_15m_dump_cvd = pd.DataFrame(
        {
            "Open": np.concatenate([[boll_c[0]], boll_c[:-1]]),
            "High": boll_c * 1.003,
            "Low": np.concatenate([boll_c[:-1] * 0.997, [92.8]]),
            "Close": boll_c,
            "Volume": np.full(50, 1000.0),
            "quote_volume": boll_c * 1000.0,
            "taker_buy_base": np.full(50, 320.0),  # Only 32% taker buy -> heavy active selling!
        },
        index=idx,
    )
    df_1h_flat = pd.DataFrame(
        {"Open": np.full(50, 100.0), "High": np.full(50, 100.5), "Low": np.full(50, 99.5), "Close": np.full(50, 100.0), "Volume": np.full(50, 1000.0)},
        index=idx,
    )
    # Active sellers dumping (32% buy ratio) -> LONG signal MUST be dropped!
    assert detect_indicator_signals("SOLUSDT", df_15m_dump_cvd, df_1h_flat, df_4h=df_1h_flat, enforce_freshness=False) == []

    # Strong 1H waterfall bear trend (ADX >= 24, price < ema20 < ema50) -> counter-trend LONG MUST be blocked!
    df_15m_good_cvd = df_15m_dump_cvd.copy()
    df_15m_good_cvd["taker_buy_base"] = 620.0
    h1_crash = np.linspace(130.0, 94.0, 50)
    df_1h_crash = pd.DataFrame(
        {"Open": h1_crash + 0.5, "High": h1_crash + 0.8, "Low": h1_crash - 0.8, "Close": h1_crash, "Volume": np.full(50, 2000.0)},
        index=idx,
    )
    assert detect_indicator_signals("SOLUSDT", df_15m_good_cvd, df_1h_crash, df_4h=df_1h_crash, enforce_freshness=False) == []


def test_turnkey_system_profiles_preserve_secrets_and_apply_atomically(tmp_path: Path):
    from backend.config import ConfigManager

    cm = ConfigManager(tmp_path / "pro_profile.json")
    # Simulate user's current risky live config with secrets configured
    cm.update(
        {
            "trading": {
                "mode": "live",
                "live_confirmed": True,
                "binance_api_key": "LIVE_BN_KEY_1234",
                "binance_api_secret": "LIVE_BN_SEC_5678",
                "top_n_market_cap": 100,
                "committee_interval_minutes": 10,
                "position_guard_allow_reverse": True,
            },
            "risk": {
                "position_sizing_mode": "risk_based",
                "risk_per_trade_pct": 10.0,
                "daily_loss_limit_pct": 50.0,
            },
            "llm": {"gemini_api_key": "AIzaLiveKey9999", "deepseek_api_key": "sk-live-deepseek"},
        }
    )

    cm.apply_system_profile("pro_steady_10x")
    s = cm.settings
    # All risky parameters cleanly fixed atomically
    assert s.risk.position_sizing_mode == "fixed_margin"
    assert s.risk.fixed_margin_pct == 10.0
    assert s.risk.fixed_leverage == 10.0
    assert s.risk.daily_loss_limit_pct == 12.0
    assert s.risk.max_consecutive_losses == 3
    assert s.trading.top_n_market_cap == 30
    assert s.trading.committee_interval_minutes == 30
    assert s.trading.ai_aggression == "balanced"
    assert s.trading.indicator_execution_mode == "smart_tiered"
    assert s.trading.position_guard_allow_reverse is False

    # Live mode and ALL API keys strictly preserved!
    assert s.trading.mode == "live"
    assert s.trading.live_confirmed is True
    assert s.trading.binance_api_key == "LIVE_BN_KEY_1234"
    assert s.llm.gemini_api_key == "AIzaLiveKey9999"
    assert s.llm.deepseek_api_key == "sk-live-deepseek"


def test_security_and_reliability_hardening_6_fixes(tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.agents.position_guard import detect_position_anomaly
    from backend.app import _LOGIN_FAILURES, app
    from backend.auth import hash_password
    from backend.config import config_manager
    from backend.trading.binance_broker import BinanceFuturesBroker

    # 1. BTCUSDT $100 Binance MIN_NOTIONAL check in RiskEngine (8x * 10% on $100 = $80 < $102 -> cleanly rejected!)
    re = RiskEngine()
    s = AppSettings()
    s.risk.position_sizing_mode = "fixed_margin"
    s.risk.fixed_margin_pct = 10.0
    s.risk.fixed_leverage = 8.0
    s.risk.risk_per_trade_pct = 5.0
    s.risk.min_rr_ratio = 1.5
    acc = {"daily_start_equity": 100.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    btc_dec = {
        "action": "OPEN_LONG",
        "symbol": "BTCUSDT",
        "order_type": "MARKET",
        "entry_price": 95000.0,
        "stop_loss": 93000.0,
        "take_profit_1": 98500.0,
        "take_profit_2": 101000.0,
    }
    audit_btc = re.audit_decision(s, btc_dec, acc, 100.0, 100.0, [], [], 95000.0, 600.0, data_source="binance_fapi")
    assert audit_btc.approved is False
    assert "最小下单额" in audit_btc.rejection_reason

    # Same $80 notional on SOLUSDT (min $20) passes cleanly!
    sol_dec = dict(btc_dec, symbol="SOLUSDT", entry_price=150.0, stop_loss=146.0, take_profit_1=157.0, take_profit_2=162.0)
    audit_sol = re.audit_decision(s, sol_dec, acc, 100.0, 100.0, [], [], 150.0, 2.0, data_source="binance_fapi")
    assert audit_sol.approved is True

    # 2. PositionGuardian does NOT false-alarm on SL progress after TP1 breakeven SL move!
    pos_be = {"side": "LONG", "entry_price": 100.0, "stop_loss": 100.12, "breakeven_moved": 1, "leverage": 10.0}
    trig_be, alerts_be = detect_position_anomaly(
        pos_be,
        {"price": 100.5, "vol_ratio": 1.0, "ema20": 100.3, "rsi14": 55.0},
        {"ema20": 100.0, "macd_hist": 0.1, "vol_ratio": 1.0},
        {"recent_bar_change_pct": 0.05},
    )
    assert trig_be is False and alerts_be == []

    # 3. Live daily-loss circuit breaker persists halted_reason + SQLite prune_old_records works
    async def _run():
        test_db = Database(tmp_path / "hard6.db")
        await test_db.init()
        await test_db.ensure_account("live", 100.0)
        for i in range(6):
            await test_db.log_event("INFO", "TEST", f"ev-{i}")
        pruned = await test_db.prune_old_records(keep_radar=2, keep_events=3, keep_snapshots=2)
        assert pruned["system_events"] == 3
        assert len(await test_db.get_events(limit=10)) == 3

        bn = BinanceFuturesBroker(test_db)
        ls = AppSettings()
        ls.trading.mode = "live"
        ls.trading.live_confirmed = True
        ls.trading.binance_api_key = "k"
        ls.trading.binance_api_secret = "s"
        ls.risk.daily_loss_limit_pct = 12.0

        class FakeLossEx:
            async def fetch_balance(self):
                return {"USDT": {"total": 85.0, "free": 85.0, "used": 0.0}, "info": {"totalUnrealizedProfit": "0"}}

            async def close(self):
                return None

        bn._create_exchange = lambda _s, _m: FakeLossEx()
        summary = await bn.get_account_summary(ls, "live")
        assert summary["halted_reason"] is not None
        assert "熔断" in summary["halted_reason"]

    asyncio.run(_run())

    # 4. Brute-force login rate limiter locks out after 8 wrong attempts (HTTP 429)
    orig_hash = config_manager.settings.security.dashboard_password_hash
    try:
        _LOGIN_FAILURES.clear()
        config_manager.update({"security": {"dashboard_password_hash": hash_password("Secret#2026")}})
        client = TestClient(app)
        for _ in range(8):
            r = client.post("/api/auth/login", json={"password": "wrong"})
            assert r.status_code == 401
        r_locked = client.post("/api/auth/login", json={"password": "wrong"})
        assert r_locked.status_code == 429
    finally:
        _LOGIN_FAILURES.clear()
        config_manager.update({"security": {"dashboard_password_hash": orig_hash}})


def test_indicators_strict_no_lookahead():
    import numpy as np
    import pandas as pd

    from backend.market.indicators import (
        compute_adx_di,
        compute_alphatrend,
        compute_chop,
        compute_cvd_metrics,
        compute_force_index,
        compute_hma,
        compute_kama,
        compute_keltner,
        compute_ker,
        compute_qqe_mod,
        compute_squeeze_momentum,
        compute_zlema,
        detect_causal_smc,
        enrich_dataframe,
    )

    n = 220
    idx = pd.date_range("2026-10-01", periods=n, freq="15min", tz="UTC")
    rng = np.random.default_rng(202612)
    closes = np.empty(n, dtype=float)
    closes[0] = 100.0
    for i in range(1, n):
        if i < 60:
            drift = 0.0025
            vol_scale = 0.004
        elif i < 110:
            drift = 0.0
            vol_scale = 0.0015  # Squeeze coil
        elif i < 150:
            drift = -0.0030
            vol_scale = 0.006
        else:
            drift = 0.0005 * np.sin(i * 0.4)
            vol_scale = 0.005
        closes[i] = max(20.0, closes[i - 1] * (1.0 + drift + rng.normal(0.0, vol_scale)))

    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.25, 0.15, n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.25, 0.15, n))
    # Inject deterministic SFP sweep and FVG gap inside the series to exercise non-trivial SMC branches
    lows[165] = np.min(lows[142:162]) - 1.5
    closes[165] = opens[165] + 0.4
    opens[175] = closes[174]
    closes[175] = opens[175] + 2.5
    highs[175] = closes[175] + 0.1
    lows[176] = highs[174] + 0.8
    closes[176] = lows[176] + 0.4
    highs[176] = closes[176] + 0.2

    volumes = rng.uniform(800.0, 2800.0, n)
    taker_ratio = np.clip(0.5 + 0.25 * np.sin(np.arange(n) * 0.2), 0.25, 0.80)
    full_df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
            "quote_volume": volumes * closes,
            "taker_buy_base": volumes * taker_ratio,
        },
        index=idx,
    )

    full_edf = enrich_dataframe(full_df)
    full_adx, full_pdi, full_mdi = compute_adx_di(full_df, 14)
    full_ker = compute_ker(full_df["Close"], 14)
    full_chop = compute_chop(full_df, 14)
    full_kama = compute_kama(full_df["Close"], er_period=10, fast=2, slow=30)
    full_hma = compute_hma(full_df["Close"], 55)
    full_zlema = compute_zlema(full_df["Close"], 21)
    full_kc_u, full_kc_m, full_kc_l = compute_keltner(full_df, 20, 1.5)
    full_sqz = compute_squeeze_momentum(full_df)
    full_at, full_at_dir = compute_alphatrend(full_df, 14, 1.0)
    full_qqe_h, full_qqe_tl, full_qqe_th = compute_qqe_mod(full_df["Close"])
    full_fi2 = compute_force_index(full_df, 2)
    full_cvd = compute_cvd_metrics(full_df, 48)
    full_smc = detect_causal_smc(full_df, 3, 20)

    float_cols = [
        "ema200",
        "adx14",
        "plus_di",
        "minus_di",
        "adx_slope",
        "ker14",
        "chop14",
        "kama",
        "hma60",
        "zlema21",
        "zlema55",
        "kc_upper",
        "kc_mid",
        "kc_lower",
        "sqz_mom",
        "bb_width_pct",
        "bb_width_pctile",
        "alphatrend",
        "qqe_hist",
        "qqe_tl",
        "qqe_thresh",
        "force_index_2",
        "force_index_13",
        "force_index_norm_2",
        "cvd_delta",
        "cvd_48",
        "cvd_pct",
    ]
    exact_cols = [
        "squeeze_on",
        "squeeze_release",
        "alphatrend_dir",
        "cvd_div",
        "bull_sfp",
        "bear_sfp",
        "bull_fvg",
        "bear_fvg",
        "sfp_signal",
        "regime",
    ]

    for t in (65, 110, 166, 177, 210):
        sub = full_df.iloc[:t].copy()
        sub_edf = enrich_dataframe(sub)
        pos = t - 1

        for col in float_cols:
            v_sub = float(sub_edf[col].iloc[pos])
            v_full = float(full_edf[col].iloc[pos])
            if np.isnan(v_sub) and np.isnan(v_full):
                continue
            assert abs(v_sub - v_full) < 1e-10, f"Lookahead leak in {col} at t={t}: {v_sub} != {v_full}"

        for col in exact_cols:
            assert sub_edf[col].iloc[pos] == full_edf[col].iloc[pos], f"Lookahead leak in {col} at t={t}"

        # Direct standalone function parity check at t - 1
        assert abs(float(compute_ker(sub["Close"], 14).iloc[pos]) - float(full_ker.iloc[pos])) < 1e-10
        assert abs(float(compute_chop(sub, 14).iloc[pos]) - float(full_chop.iloc[pos])) < 1e-10
        assert abs(float(compute_kama(sub["Close"], 10, 2, 30).iloc[pos]) - float(full_kama.iloc[pos])) < 1e-10
        assert abs(float(compute_hma(sub["Close"], 55).iloc[pos]) - float(full_hma.iloc[pos])) < 1e-10
        assert abs(float(compute_zlema(sub["Close"], 21).iloc[pos]) - float(full_zlema.iloc[pos])) < 1e-10
        s_adx, s_pdi, s_mdi = compute_adx_di(sub, 14)
        assert abs(float(s_adx.iloc[pos]) - float(full_adx.iloc[pos])) < 1e-10
        assert abs(float(s_pdi.iloc[pos]) - float(full_pdi.iloc[pos])) < 1e-10
        assert abs(float(s_mdi.iloc[pos]) - float(full_mdi.iloc[pos])) < 1e-10
        s_kcu, s_kcm, s_kcl = compute_keltner(sub, 20, 1.5)
        assert abs(float(s_kcu.iloc[pos]) - float(full_kc_u.iloc[pos])) < 1e-10
        assert abs(float(s_kcm.iloc[pos]) - float(full_kc_m.iloc[pos])) < 1e-10
        assert abs(float(s_kcl.iloc[pos]) - float(full_kc_l.iloc[pos])) < 1e-10
        s_sqz = compute_squeeze_momentum(sub)
        assert bool(s_sqz["squeeze_on"].iloc[pos]) == bool(full_sqz["squeeze_on"].iloc[pos])
        assert bool(s_sqz["squeeze_release"].iloc[pos]) == bool(full_sqz["squeeze_release"].iloc[pos])
        assert abs(float(s_sqz["sqz_mom"].iloc[pos]) - float(full_sqz["sqz_mom"].iloc[pos])) < 1e-10
        s_at, s_atd = compute_alphatrend(sub, 14, 1.0)
        assert abs(float(s_at.iloc[pos]) - float(full_at.iloc[pos])) < 1e-10
        assert int(s_atd.iloc[pos]) == int(full_at_dir.iloc[pos])
        s_qh, s_qtl, s_qth = compute_qqe_mod(sub["Close"])
        assert abs(float(s_qh.iloc[pos]) - float(full_qqe_h.iloc[pos])) < 1e-10
        assert abs(float(s_qtl.iloc[pos]) - float(full_qqe_tl.iloc[pos])) < 1e-10
        assert abs(float(s_qth.iloc[pos]) - float(full_qqe_th.iloc[pos])) < 1e-10
        assert abs(float(compute_force_index(sub, 2).iloc[pos]) - float(full_fi2.iloc[pos])) < 1e-10
        s_cvd = compute_cvd_metrics(sub, 48)
        assert abs(float(s_cvd["cvd_48"].iloc[pos]) - float(full_cvd["cvd_48"].iloc[pos])) < 1e-10
        assert s_cvd["cvd_div"].iloc[pos] == full_cvd["cvd_div"].iloc[pos]
        s_smc = detect_causal_smc(sub, 3, 20)
        for col in ("bull_sfp", "bear_sfp", "bull_fvg", "bear_fvg", "sfp_signal"):
            assert s_smc[col].iloc[pos] == full_smc[col].iloc[pos]

    # Future shock mutation test: mutating bars >= 150 must leave bars < 150 identical
    shocked = full_df.copy()
    shocked.iloc[150:, shocked.columns.get_loc("Close")] *= 5.0
    shocked.iloc[150:, shocked.columns.get_loc("High")] *= 5.0
    shocked.iloc[150:, shocked.columns.get_loc("Low")] *= 5.0
    shocked_edf = enrich_dataframe(shocked)
    for col in float_cols:
        diff = np.nanmax(np.abs(shocked_edf[col].iloc[:150].to_numpy(dtype=float) - full_edf[col].iloc[:150].to_numpy(dtype=float)))
        assert diff < 1e-10


def test_regime_routing_7_strategies_and_oi_quadrants():
    from datetime import datetime, timezone

    import numpy as np
    import pandas as pd

    from backend.market.indicator_strategies import (
        _count_pullbacks_since_cross,
        detect_indicator_signals,
        evaluate_binance_coin_intelligence,
    )
    from backend.market.indicators import classify_market_regime, enrich_dataframe

    def build_ohlcv(
        closes,
        opens=None,
        highs=None,
        lows=None,
        vols=None,
        taker_ratios=None,
        freq: str = "15min",
    ) -> pd.DataFrame:
        n = len(closes)
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=15), periods=n, freq=freq, tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.002
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.998
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        tr = np.array(taker_ratios, dtype=float) if taker_ratios is not None else np.full(n, 0.55)
        return pd.DataFrame(
            {
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": v,
                "quote_volume": v * c,
                "taker_buy_base": v * tr,
            },
            index=idx,
        )

    # 1. HIGH_VOL_CHAOS blocks breakout signals & RiskEngine indicator entry
    c_sqz = [100.0 + (1.2 if i % 4 < 2 else -1.2) for i in range(90)] + [100.0 + (0.04 if i % 2 == 0 else -0.04) for i in range(28)] + [101.8, 103.8]
    o_sqz = [100.0] * 118 + [100.1, 101.8]
    h_sqz = [p + 0.8 for p in c_sqz[:90]] + [p + 0.12 for p in c_sqz[90:118]] + [102.0, 104.0]
    l_sqz = [p - 0.8 for p in c_sqz[:90]] + [p - 0.12 for p in c_sqz[90:118]] + [100.05, 101.7]
    v_sqz = [1000.0] * 118 + [2200.0, 3200.0]
    tr_sqz = [0.52] * 118 + [0.64, 0.68]
    df_sqz_15m = build_ohlcv(c_sqz, opens=o_sqz, highs=h_sqz, lows=l_sqz, vols=v_sqz, taker_ratios=tr_sqz)

    chaos_c = [100.0 + (2.5 if i % 2 == 0 else -2.5) for i in range(60)]
    df_chaos_1h = build_ohlcv(
        chaos_c,
        opens=[100.0] * 60,
        highs=[p + 4.5 for p in chaos_c],
        lows=[p - 4.5 for p in chaos_c],
        freq="1h",
    )
    assert classify_market_regime(df_chaos_1h, df_sqz_15m) == "HIGH_VOL_CHAOS"
    assert detect_indicator_signals("SOLUSDT", df_sqz_15m, df_chaos_1h, df_4h=df_chaos_1h, enforce_freshness=False) == []

    re = RiskEngine()
    acc = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    chaos_dec = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "selected_strategy": "SQUEEZE_VCP_BREAKOUT",
        "market_regime": "HIGH_VOL_CHAOS",
        "entry_price": 100.0,
        "stop_loss": 97.5,
        "take_profit_1": 104.5,
        "take_profit_2": 109.0,
    }
    chaos_audit = re.audit_decision(
        AppSettings(), chaos_dec, acc, 10000.0, 10000.0, [], [], 100.0, 4.5, regime_context={"regime": "HIGH_VOL_CHAOS"}
    , data_source="binance_fapi")
    assert chaos_audit.approved is False
    assert "HIGH_VOL_CHAOS" in chaos_audit.rejection_reason

    # 2. Squeeze_Release triggers SQUEEZE_VCP_BREAKOUT and suppresses counter-trend BOLL short
    df_sqz_1h = build_ohlcv(
        [100.0] * 55 + [100.1, 100.2, 100.3, 100.4, 100.5],
        highs=[100.4] * 55 + [100.5] * 5,
        lows=[99.6] * 55 + [99.8] * 5,
        freq="1h",
    )
    edf_sqz_15m = enrich_dataframe(df_sqz_15m)
    assert bool(edf_sqz_15m["squeeze_release"].iloc[-1]) is True
    sigs_sqz = detect_indicator_signals("SOLUSDT", df_sqz_15m, df_sqz_1h, df_4h=df_sqz_1h, enforce_freshness=False)
    assert any(s["strategy"] == "SQUEEZE_VCP_BREAKOUT" and s["action"] == "OPEN_LONG" for s in sigs_sqz)
    assert not any(s["strategy"] == "BOLL_EXTREME_REVERSION" and s["action"] == "OPEN_SHORT" for s in sigs_sqz)

    # 3. HOLY_GRAIL_FIRST_PULLBACK allows pullback #1 and blocks pullback #3+
    trend_1h_c = [90.0 + 0.38 * i for i in range(80)]
    df_trend_1h = build_ohlcv(
        trend_1h_c,
        opens=[p - 0.3 for p in trend_1h_c],
        highs=[p + 0.15 for p in trend_1h_c],
        lows=[p - 0.35 for p in trend_1h_c],
        vols=[1200.0] * 80,
        taker_ratios=[0.60] * 80,
        freq="1h",
    )
    assert classify_market_regime(df_trend_1h) == "TRENDING_UP"

    # Pullback #1 construction: downtrend (EMA20<EMA50), cross upward, impulse, 1 pullback to EMA20, bounce bar
    pb1_c = (
        [105.0 - 0.25 * i for i in range(30)]  # 0..29: 105 -> 97.75
        + [97.75 + 0.55 * i for i in range(30)]  # 30..59: 97.75 -> 113.70
        + [113.5, 111.2, 109.8, 113.8]  # 60..63: pullback #1 then strong bounce
    )
    pb1_o = [pb1_c[0]] + pb1_c[:-1]
    pb1_h = [max(o, c) + 0.15 for o, c in zip(pb1_o, pb1_c)]
    pb1_l = [min(o, c) - 0.15 for o, c in zip(pb1_o, pb1_c)]
    pb1_l[-2] = 107.8  # Explicitly dips into EMA20 zone on bar -2
    pb1_h[-2] = 111.5
    pb1_l[-1] = 109.6
    pb1_h[-1] = 114.2
    pb1_v = [1000.0] * 60 + [1050.0, 1200.0, 1300.0, 1900.0]
    pb1_tr = [0.58] * 61 + [0.48, 0.55, 0.66]
    df_pb1_15m = build_ohlcv(pb1_c, opens=pb1_o, highs=pb1_h, lows=pb1_l, vols=pb1_v, taker_ratios=pb1_tr)
    edf_pb1 = enrich_dataframe(df_pb1_15m)
    assert _count_pullbacks_since_cross(edf_pb1, "LONG") == 1
    sigs_pb1 = detect_indicator_signals("SOLUSDT", df_pb1_15m, df_trend_1h, df_4h=df_trend_1h, enforce_freshness=False)
    hg_pb1 = [s for s in sigs_pb1 if s["strategy"] == "HOLY_GRAIL_FIRST_PULLBACK" and s["action"] == "OPEN_LONG"]
    assert len(hg_pb1) == 1
    assert hg_pb1[0]["pullback_idx"] == 1

    # Pullback #3+ construction: 3 distinct pullback episodes after the cross
    pb3_c = (
        [105.0 - 0.25 * i for i in range(30)]
        + [97.75 + 0.55 * i for i in range(26)]  # 30..55: -> 111.5
        + [108.5, 113.5, 114.8, 115.6]  # PB #1 -> rally well above EMA20*1.005
        + [111.0, 116.5, 118.0, 119.2]  # PB #2 -> rally well above EMA20*1.005
        + [114.0, 113.2, 118.5]  # PB #3 -> bounce
    )
    pb3_o = [pb3_c[0]] + pb3_c[:-1]
    pb3_h = [max(o, c) + 0.15 for o, c in zip(pb3_o, pb3_c)]
    pb3_l = [min(o, c) - 0.15 for o, c in zip(pb3_o, pb3_c)]
    pb3_l[56] = 107.0  # PB #1 touch
    pb3_l[60] = 109.5  # PB #2 touch
    pb3_l[-2] = 111.5  # PB #3 touch
    pb3_h[-2] = 114.5
    pb3_v = [1000.0] * (len(pb3_c) - 1) + [2000.0]
    pb3_tr = [0.60] * len(pb3_c)
    df_pb3_15m = build_ohlcv(pb3_c, opens=pb3_o, highs=pb3_h, lows=pb3_l, vols=pb3_v, taker_ratios=pb3_tr)
    edf_pb3 = enrich_dataframe(df_pb3_15m)
    assert _count_pullbacks_since_cross(edf_pb3, "LONG") >= 3
    sigs_pb3 = detect_indicator_signals("SOLUSDT", df_pb3_15m, df_trend_1h, df_4h=df_trend_1h, enforce_freshness=False)
    assert not any(s["strategy"] == "HOLY_GRAIL_FIRST_PULLBACK" for s in sigs_pb3)

    # 4. SFP_LIQUIDITY_SWEEP detects causal sweep + taker/CVD confirmation
    sfp_c = [100.0 + (0.35 if i % 4 < 2 else -0.35) for i in range(58)] + [99.6, 100.1]
    sfp_o = [sfp_c[0]] + sfp_c[:-1]
    sfp_h = [max(o, c) + 0.25 for o, c in zip(sfp_o, sfp_c)]
    sfp_l = [min(o, c) - 0.25 for o, c in zip(sfp_o, sfp_c)]
    sfp_l[45] = 98.8  # Liquidity pool low inside [t-22..t-3]
    sfp_l[-1] = 97.6  # Sweep below l_pool - 0.05*atr, close recovers above 98.8 with long lower wick
    sfp_v = [1000.0] * 59 + [2400.0]
    sfp_tr = [0.46] * 57 + [0.58, 0.62, 0.68]
    df_sfp_15m = build_ohlcv(sfp_c, opens=sfp_o, highs=sfp_h, lows=sfp_l, vols=sfp_v, taker_ratios=sfp_tr)
    df_ranging_1h = build_ohlcv(
        [100.0 + (0.3 if i % 2 == 0 else -0.3) for i in range(60)],
        highs=[100.6] * 60,
        lows=[99.4] * 60,
        freq="1h",
    )
    sigs_sfp = detect_indicator_signals("SOLUSDT", df_sfp_15m, df_ranging_1h, df_4h=df_ranging_1h, enforce_freshness=False)
    assert any(s["strategy"] == "SFP_LIQUIDITY_SWEEP" and s["action"] == "OPEN_LONG" for s in sigs_sfp)

    # Without buyer absorption (active sellers 35%), SFP LONG is blocked
    df_sfp_dump = df_sfp_15m.copy()
    df_sfp_dump["taker_buy_base"] = df_sfp_dump["Volume"] * 0.35
    sigs_sfp_dump = detect_indicator_signals("SOLUSDT", df_sfp_dump, df_ranging_1h, df_4h=df_ranging_1h, enforce_freshness=False)
    assert not any(s["strategy"] == "SFP_LIQUIDITY_SWEEP" for s in sigs_sfp_dump)

    # 5. evaluate_binance_coin_intelligence OI 4-quadrant scoring + $20M volume + 15m pre-settlement window
    base_trend_long = {
        "strategy": "SQUEEZE_VCP_BREAKOUT",
        "side": "LONG",
        "confidence": 80,
        "taker_buy_pct": 60.0,
        "cvd_div": "NONE",
    }
    base_trend_short = dict(base_trend_long, side="SHORT", taker_buy_pct=40.0)
    base_rev_long = dict(base_trend_long, strategy="SFP_LIQUIDITY_SWEEP", cvd_div="BULL")
    base_rev_short = dict(base_trend_short, strategy="SFP_LIQUIDITY_SWEEP", cvd_div="BEAR")

    radar_ok = {"quote_volume_24h": 180_000_000, "circulating_ratio": 0.9, "change_4h_pct": 2.4}
    radar_dn = {"quote_volume_24h": 180_000_000, "circulating_ratio": 0.9, "change_4h_pct": -2.4}
    normal_utc = datetime(2026, 12, 9, 5, 30, tzinfo=timezone.utc)
    pre_settle_utc = datetime(2026, 12, 9, 7, 48, tzinfo=timezone.utc)

    # $17M < $20M min volume rejected
    ok_vol, _, _ = evaluate_binance_coin_intelligence(
        base_trend_long, {"quote_volume_24h": 17_000_000, "circulating_ratio": 0.9}, {"funding_rate_pct": 0.01}, now_utc=normal_utc
    )
    assert ok_vol is False

    # Pre-settlement 15m window blocks +0.045% (>= 0.04%), while normal window allows it
    ok_pre, _, _ = evaluate_binance_coin_intelligence(
        base_trend_long, radar_ok, {"funding_rate_pct": 0.045, "oi_change_4h_pct": 3.0}, now_utc=pre_settle_utc
    )
    assert ok_pre is False
    ok_norm, _, _ = evaluate_binance_coin_intelligence(
        base_trend_long, radar_ok, {"funding_rate_pct": 0.045, "oi_change_4h_pct": 3.0}, now_utc=normal_utc
    )
    assert ok_norm is True

    # Q1: Price up + OI up -> boosts LONG trend
    ok_q1, score_q1, msg_q1 = evaluate_binance_coin_intelligence(
        base_trend_long, radar_ok, {"funding_rate_pct": -0.01, "oi_change_4h_pct": 4.0}, now_utc=normal_utc
    )
    assert ok_q1 is True and "Q1" in msg_q1 and score_q1 >= 90.0

    # Q2: Price up + OI down -> penalizes LONG trend, rewards SHORT reversion
    _, score_q2_long, msg_q2_long = evaluate_binance_coin_intelligence(
        base_trend_long, radar_ok, {"funding_rate_pct": 0.01, "oi_change_4h_pct": -4.0}, now_utc=normal_utc
    )
    assert "Q2" in msg_q2_long and score_q2_long < score_q1
    ok_q2_short, score_q2_short, msg_q2_short = evaluate_binance_coin_intelligence(
        base_rev_short, radar_ok, {"funding_rate_pct": 0.01, "oi_change_4h_pct": -4.0}, now_utc=normal_utc
    )
    assert ok_q2_short is True and "Q2" in msg_q2_short and score_q2_short >= 88.0

    # Q3: Price down + OI up -> boosts SHORT trend; extreme negative FR + BULL CVD triggers squeeze boost on LONG
    ok_q3_short, score_q3_short, msg_q3_short = evaluate_binance_coin_intelligence(
        base_trend_short, radar_dn, {"funding_rate_pct": 0.01, "oi_change_4h_pct": 3.5}, now_utc=normal_utc
    )
    assert ok_q3_short is True and "Q3" in msg_q3_short and score_q3_short >= 88.0
    ok_q3_sqz, score_q3_sqz, msg_q3_sqz = evaluate_binance_coin_intelligence(
        base_rev_long, radar_dn, {"funding_rate_pct": -0.03, "oi_change_4h_pct": 3.5}, now_utc=normal_utc
    )
    assert ok_q3_sqz is True and "Q3" in msg_q3_sqz and score_q3_sqz >= 95.0

    # Q4: Price down + OI down -> penalizes SHORT trend, boosts LONG reversion
    _, score_q4_short, msg_q4_short = evaluate_binance_coin_intelligence(
        base_trend_short, radar_dn, {"funding_rate_pct": 0.0, "oi_change_4h_pct": -4.5}, now_utc=normal_utc
    )
    assert "Q4" in msg_q4_short and score_q4_short < 81.0
    ok_q4_long, score_q4_long, msg_q4_long = evaluate_binance_coin_intelligence(
        base_rev_long, radar_dn, {"funding_rate_pct": 0.0, "oi_change_4h_pct": -4.5}, now_utc=normal_utc
    )
    assert ok_q4_long is True and "Q4" in msg_q4_long and score_q4_long >= 90.0


def test_chandelier_ratchet_carver_vol_scaling_time_stop_and_config_roundtrip(tmp_path: Path):
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from backend.agents.position_guard import detect_position_anomaly
    from backend.app import app
    from backend.config import config_manager
    from backend.trading.risk_engine import compute_chandelier_sl

    # 1. Chandelier peak_price monotonic ratchet (PaperBroker + compute_chandelier_sl)
    async def _run():
        db_c = Database(tmp_path / "chandelier.db")
        await db_c.init()
        await db_c.ensure_account("paper", 5000.0)
        broker = PaperBroker(db_c)
        s = AppSettings()

        open_r = await broker.execute_order(
            s,
            {
                "action": "OPEN_LONG",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "HOLY_GRAIL_FIRST_PULLBACK",
                "regime": "TRENDING_UP",
                "entry_price": 100.0,
                "stop_loss": 98.0,
                "tp1_price": 104.0,
                "tp2_price": 120.0,
                "quantity": 5.0,
                "notional_usdt": 500.0,
                "margin_usdt": 50.0,
                "leverage": 10.0,
                "risk_usdt": 10.0,
                "rr_ratio": 5.0,
            },
            current_price=100.0,
        )
        pos0 = await db_c.get_position(open_r["position_id"])
        assert pos0 is not None and pos0["peak_price"] == pytest.approx(pos0["entry_price"], rel=1e-4)

        # Hit TP1 at 104.5 -> moves SL to breakeven (entry * 1.0018), peak_price = 104.5
        await broker.process_market_ticks(s, {"ETHUSDT": 104.5})
        pos1 = await db_c.get_position(open_r["position_id"])
        assert pos1["tp1_hit"] == 1
        assert pos1["peak_price"] == pytest.approx(104.5, rel=1e-4)
        assert pos1["stop_loss"] > pos1["entry_price"] * 1.0015

        # Advance to 110.0 (>= 2.8 * initial_risk -> progressive 1.4*ATR tightening)
        evs_up = await broker.process_market_ticks(s, {"ETHUSDT": 110.0}, atr_15m_map={"ETHUSDT": 1.0})
        assert any(e["type"] == "trailing_stop_moved" for e in evs_up)
        pos2 = await db_c.get_position(open_r["position_id"])
        assert pos2["peak_price"] == pytest.approx(110.0, rel=1e-4)
        assert pos2["stop_loss"] == pytest.approx(108.6, rel=1e-3)

        # Retrace to 109.0 -> peak_price stays 110.0 and stop_loss NEVER moves down
        await broker.process_market_ticks(s, {"ETHUSDT": 109.0}, atr_15m_map={"ETHUSDT": 1.0})
        pos3 = await db_c.get_position(open_r["position_id"])
        assert pos3["peak_price"] == pytest.approx(110.0, rel=1e-4)
        assert pos3["stop_loss"] == pytest.approx(pos2["stop_loss"], rel=1e-6)

    asyncio.run(_run())

    # Also verify SHORT Chandelier monotonic ratchet
    short_sl = compute_chandelier_sl("SHORT", 100.0, 102.0, 99.8, 92.0, 93.0, atr15=1.0)
    assert short_sl is not None and short_sl == pytest.approx(93.4, rel=1e-4)
    assert compute_chandelier_sl("SHORT", 100.0, 102.0, short_sl, 92.0, 94.0, atr15=1.5) is None

    # 2. Continuous Carver volatility scaling across ATR% spectrum
    re = RiskEngine()
    s_vol = AppSettings()
    s_vol.risk.position_sizing_mode = "fixed_margin"
    s_vol.risk.fixed_margin_pct = 10.0
    s_vol.risk.fixed_leverage = 20.0
    s_vol.risk.risk_per_trade_pct = 8.0
    s_vol.risk.volatility_auto_deleverage = True
    s_vol.risk.max_sl_distance_pct = 15.0
    s_vol.risk.max_same_dir_risk_pct = 30.0
    s_vol.risk.min_rr_ratio = 1.5
    acc_v = {"daily_start_equity": 1000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    lev_results = []
    for atr_val in (1.5, 2.5, 3.8, 5.0):
        dec_v = {
            "action": "OPEN_LONG",
            "symbol": "SOLUSDT",
            "order_type": "MARKET",
            "selected_strategy": "HOLY_GRAIL_FIRST_PULLBACK",
            "market_regime": "TRENDING_UP",
            "entry_price": 100.0,
            "stop_loss": 97.0,
            "take_profit_1": 105.0,
            "take_profit_2": 110.0,
        }
        aud_v = re.audit_decision(s_vol, dec_v, acc_v, 1000.0, 1000.0, [], [], 100.0, atr_val, data_source="binance_fapi")
        assert aud_v.approved is True and aud_v.sized_order is not None
        lev_results.append(aud_v.sized_order["leverage"])
    assert lev_results == [20.0, 15.0, 10.0, 8.0]

    # 3. PositionGuardian Time-Stop test (>240m, not tp1_hit, |move| < 0.5%)
    now_t = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    stale_pos = {
        "symbol": "SOLUSDT",
        "side": "LONG",
        "entry_price": 100.0,
        "stop_loss": 97.0,
        "leverage": 10.0,
        "tp1_hit": 0,
        "opened_at": (now_t - timedelta(minutes=255)).isoformat(),
    }
    calm_5m = {"price": 100.2, "vol_ratio": 1.0, "ema20": 100.1, "rsi14": 52.0}
    calm_15m = {"price": 100.2, "ema20": 100.1, "macd_hist": 0.05, "vol_ratio": 1.0, "supertrend_dir": "BULL", "supertrend_flip": ""}
    calm_btc = {"recent_bar_change_pct": 0.05}
    trig_ts, alerts_ts = detect_position_anomaly(stale_pos, calm_5m, calm_15m, calm_btc, now_utc=now_t)
    assert trig_ts is True and any("时间止损" in a for a in alerts_ts)

    fresh_pos = dict(stale_pos, opened_at=(now_t - timedelta(minutes=90)).isoformat())
    trig_fresh, _ = detect_position_anomaly(fresh_pos, calm_5m, calm_15m, calm_btc, now_utc=now_t)
    assert trig_fresh is False

    # 4. New config & UI flags round-trip test
    flag_keys = (
        "regime_filter_enabled",
        "strat_squeeze_breakout",
        "strat_holy_grail_pullback",
        "strat_sfp_sweep",
    )
    orig_flags = {k: getattr(config_manager.settings.trading, k) for k in flag_keys}
    try:
        with TestClient(app) as client:
            r_get = client.get("/api/settings")
            assert r_get.status_code == 200
            tr_init = r_get.json()["settings"]["trading"]
            for k in flag_keys:
                assert k in tr_init

            patch_flags = {
                "regime_filter_enabled": False,
                "strat_squeeze_breakout": False,
                "strat_holy_grail_pullback": True,
                "strat_sfp_sweep": False,
            }
            r_post = client.post("/api/settings", json={"trading": patch_flags})
            assert r_post.status_code == 200
            tr_after = client.get("/api/settings").json()["settings"]["trading"]
            for k, val in patch_flags.items():
                assert tr_after[k] is val
    finally:
        config_manager.update({"trading": orig_flags})

    root_dir = Path(__file__).resolve().parent.parent
    html_txt = (root_dir / "frontend" / "index.html").read_text(encoding="utf-8")
    js_txt = (root_dir / "frontend" / "app.js").read_text(encoding="utf-8")
    for el_id in (*flag_keys, "radar-regime-pill"):
        assert el_id in html_txt
        assert el_id in js_txt


def test_symmetric_shorts_decay_guard_and_kline_limits(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from backend.config import ConfigManager, SYSTEM_PROFILES
    from backend.market.indicator_strategies import _count_pullbacks_since_cross, detect_indicator_signals
    from backend.market.indicators import classify_market_regime, enrich_dataframe
    from backend.trading.engine import TradingEngine

    # 1. All 3 SYSTEM_PROFILES include the 4 new strategy & regime flags
    for prof_name, prof in SYSTEM_PROFILES.items():
        tr = prof["trading"]
        for k in ("strat_squeeze_breakout", "strat_holy_grail_pullback", "strat_sfp_sweep", "regime_filter_enabled"):
            assert k in tr, f"Missing {k} in profile {prof_name}"

    def build_df(closes, opens=None, highs=None, lows=None, vols=None, taker_ratios=None, freq="15min"):
        n = len(closes)
        idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=15), periods=n, freq=freq, tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.002
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.998
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        tr = np.array(taker_ratios, dtype=float) if taker_ratios is not None else np.full(n, 0.45)
        return pd.DataFrame(
            {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v, "quote_volume": v * c, "taker_buy_base": v * tr},
            index=idx,
        )

    # 2. Symmetric SHORT checks: SQUEEZE_VCP_BREAKOUT SHORT & HOLY_GRAIL_FIRST_PULLBACK SHORT & SFP SHORT
    c_sqz_dn = [100.0 + (1.2 if i % 4 < 2 else -1.2) for i in range(90)] + [100.0 + (0.04 if i % 2 == 0 else -0.04) for i in range(28)] + [98.2, 96.2]
    o_sqz_dn = [100.0] * 118 + [99.9, 98.2]
    h_sqz_dn = [p + 0.8 for p in c_sqz_dn[:90]] + [p + 0.12 for p in c_sqz_dn[90:118]] + [99.95, 98.3]
    l_sqz_dn = [p - 0.8 for p in c_sqz_dn[:90]] + [p - 0.12 for p in c_sqz_dn[90:118]] + [98.0, 96.0]
    df_sqz_dn_15m = build_df(c_sqz_dn, opens=o_sqz_dn, highs=h_sqz_dn, lows=l_sqz_dn, vols=[1000.0] * 118 + [2200.0, 3200.0], taker_ratios=[0.48] * 118 + [0.36, 0.32])
    df_sqz_dn_1h = build_df([100.0] * 55 + [99.9, 99.8, 99.7, 99.6, 99.5], highs=[100.4] * 55 + [100.2] * 5, lows=[99.6] * 55 + [99.4] * 5, freq="1h")
    sigs_sqz_dn = detect_indicator_signals("SOLUSDT", df_sqz_dn_15m, df_sqz_dn_1h, df_4h=df_sqz_dn_1h, enforce_freshness=False)
    assert any(s["strategy"] == "SQUEEZE_VCP_BREAKOUT" and s["action"] == "OPEN_SHORT" for s in sigs_sqz_dn)

    bear_1h_c = [120.0 - 0.38 * i for i in range(80)]
    df_bear_1h = build_df(bear_1h_c, opens=[p + 0.3 for p in bear_1h_c], highs=[p + 0.35 for p in bear_1h_c], lows=[p - 0.15 for p in bear_1h_c], vols=[1200.0] * 80, taker_ratios=[0.40] * 80, freq="1h")
    assert classify_market_regime(df_bear_1h) == "TRENDING_DOWN"
    pb_dn_c = [95.0 + 0.25 * i for i in range(30)] + [102.25 - 0.55 * i for i in range(30)] + [86.5, 88.8, 90.2, 86.2]
    pb_dn_o = [pb_dn_c[0]] + pb_dn_c[:-1]
    pb_dn_h = [max(o, c) + 0.15 for o, c in zip(pb_dn_o, pb_dn_c)]
    pb_dn_l = [min(o, c) - 0.15 for o, c in zip(pb_dn_o, pb_dn_c)]
    pb_dn_h[-2] = 92.2
    pb_dn_l[-2] = 88.5
    pb_dn_h[-1] = 86.4
    pb_dn_l[-1] = 85.8
    df_pb_dn_15m = build_df(pb_dn_c, opens=pb_dn_o, highs=pb_dn_h, lows=pb_dn_l, vols=[1000.0] * 60 + [1050.0, 1200.0, 1300.0, 1900.0], taker_ratios=[0.42] * 61 + [0.52, 0.45, 0.34])
    assert _count_pullbacks_since_cross(enrich_dataframe(df_pb_dn_15m), "SHORT") == 1
    sigs_pb_dn = detect_indicator_signals("SOLUSDT", df_pb_dn_15m, df_bear_1h, df_4h=df_bear_1h, enforce_freshness=False)
    assert any(s["strategy"] == "HOLY_GRAIL_FIRST_PULLBACK" and s["action"] == "OPEN_SHORT" for s in sigs_pb_dn)

    # 3. Alpha Decay Guard + Engine kline limits (240 for 15m/1h, 120 for 4h)
    async def _run():
        cm = ConfigManager(tmp_path / "decay_settings.json")
        cm.update({"trading": {"mode": "paper", "indicator_engine_enabled": True, "indicator_execution_mode": "auto_direct"}, "risk": {"btc_trend_guard_enabled": False, "macro_blackout_enabled": False}})
        tdb = Database(tmp_path / "decay.db")
        await tdb.init()
        await tdb.ensure_account("paper", 5000.0)
        for i in range(16):
            pid = await tdb.create_position(
                {
                    "mode": "paper",
                    "symbol": "SOLUSDT",
                    "side": "LONG",
                    "strategy": "BOLL_EXTREME_REVERSION",
                    "regime": "RANGING",
                    "status": "CLOSED",
                    "entry_price": 100.0,
                    "mark_price": 99.0 if i < 13 else 101.0,
                    "peak_price": 100.5,
                    "quantity": 1.0,
                    "remaining_qty": 0.0,
                    "notional_usdt": 100.0,
                    "margin_usdt": 10.0,
                    "leverage": 10.0,
                    "stop_loss": 98.0,
                    "initial_stop_loss": 98.0,
                    "tp1_price": 103.0,
                    "tp2_price": 106.0,
                    "realized_pnl": -10.0 if i < 13 else 12.0,
                    "funding_paid": 0.0,
                    "opened_at": "2026-12-01T00:00:00+00:00",
                    "closed_at": f"2026-12-02T{i:02d}:00:00+00:00",
                }
            )
            assert pid > 0

        eng = TradingEngine(cfg_mgr=cm, database=tdb)
        decay = await eng.get_strategy_decay_status("paper")
        assert decay["BOLL_EXTREME_REVERSION"]["degraded"] is True
        assert decay["BOLL_EXTREME_REVERSION"]["action"] == "ai_review"

        # Verify engine fetches 240/240/120 klines and downgrades degraded strategy to AI review
        await tdb.save_radar_scan(
            universe_size=1,
            btc_price=95000.0,
            btc_change_24h=0.5,
            top_candidates=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 280_000_000, "circulating_ratio": 0.9, "score": 88.0}],
            all_scores=[{"symbol": "SOLUSDT", "base": "SOL", "quote_volume_24h": 280_000_000, "circulating_ratio": 0.9, "score": 88.0}],
        )
        boll_c = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.6]
        df_b15 = build_df(boll_c, opens=boll_c[:-1] + [94.4], highs=[p * 1.003 for p in boll_c[:-1]] + [94.9], lows=[p * 0.997 for p in boll_c[:-1]] + [92.8], taker_ratios=[0.64] * 50)
        df_b1h = build_df([100.0] * 48 + [98.5, 96.0], taker_ratios=[0.58] * 50, freq="1h")
        df_b4h = build_df([100.0] * 40, taker_ratios=[0.52] * 40, freq="4h")
        fetched_limits: list[tuple[str, int]] = []

        async def fake_klines(sym: str, interval: str = "1h", limit: int = 60):
            fetched_limits.append((interval, limit))
            src = df_b15 if interval == "15m" else (df_b1h if interval == "1h" else df_b4h)
            out = src.copy()
            step = {"15m": "15min", "1h": "1h", "4h": "4h"}[interval]
            out.index = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(step), periods=len(out), freq=step, tz="UTC")
            out.attrs["data_source"] = "binance_fapi"
            return out

        async def fake_deriv(sym: str):
            return {"funding_rate_pct": -0.015, "oi_change_4h_pct": 4.2, "top_long_short_ratio": 1.05}

        async def fake_comm(trigger_type="manual", demo_mode=False, precomputed_scan=None):
            return {"session_id": 77, "execution_summary": f"reviewed:{trigger_type}"}

        eng.market.get_klines = fake_klines
        eng.market.get_derivatives_metrics = fake_deriv
        eng.run_committee_cycle = fake_comm

        res = await eng.run_indicator_strategy_scan(force=True)
        assert ("15m", 240) in fetched_limits
        assert ("1h", 240) in fetched_limits
        assert ("4h", 120) in fetched_limits
        assert res["status"] == "delegated_to_ai"
        assert res["alpha_decay_downgraded"] is True
        await eng.stop()

    asyncio.run(_run())


def test_profit_asymmetry_anti_churn_and_guard_discipline(tmp_path: Path):
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from backend.agents.position_guard import detect_position_anomaly
    from backend.app import app
    from backend.config import ConfigManager
    from backend.trading.engine import TradingEngine

    now_utc = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)
    re = RiskEngine()
    settings = AppSettings()
    acc = {"daily_start_equity": 1000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}

    # 1. RiskEngine blocks premature AI CLOSE_POSITION on recent normal-fluctuation trade (like RENDERUSDT +0.08%)
    fresh_open = {
        "symbol": "RENDERUSDT",
        "side": "LONG",
        "entry_price": 1.1380,
        "mark_price": 1.1389,
        "tp1_hit": 0,
        "opened_at": (now_utc - timedelta(minutes=25)).isoformat(),
    }
    close_dec = {
        "action": "CLOSE_POSITION",
        "symbol": "RENDERUSDT",
        "confidence": 78,
    }
    blocked = re.audit_decision(
        settings=settings,
        decision=close_dec,
        account_state=acc,
        equity=1000.0,
        available_balance=900.0,
        open_positions=[fresh_open],
        pending_orders=[],
        current_price=1.1389,
        atr_1h=0.02,
        now_utc=now_utc,
    data_source="binance_fapi")
    assert blocked.approved is False
    assert "防手贱早平保护" in blocked.rejection_reason

    # Allowed when held >= 120m, OR move >= +1.5%, OR tp1_hit, OR high-conf adverse/shock
    aged_open = dict(fresh_open, opened_at=(now_utc - timedelta(minutes=135)).isoformat())
    assert (
        re.audit_decision(
            settings, close_dec, acc, 1000.0, 900.0, [aged_open], [], 1.1389, 0.02, now_utc=now_utc
        , data_source="binance_fapi").approved
        is True
    )
    assert (
        re.audit_decision(
            settings, close_dec, acc, 1000.0, 900.0, [fresh_open], [], 1.1600, 0.02, now_utc=now_utc
        , data_source="binance_fapi").approved
        is True
    )
    tp1_open = dict(fresh_open, tp1_hit=1)
    assert (
        re.audit_decision(
            settings, close_dec, acc, 1000.0, 900.0, [tp1_open], [], 1.1389, 0.02, now_utc=now_utc
        , data_source="binance_fapi").approved
        is True
    )

    # 2. detect_position_anomaly does NOT panic on 65% SL progress or 5m EMA20 break alone
    no_panic_pos = {
        "symbol": "NEARUSDT",
        "side": "LONG",
        "entry_price": 100.0,
        "stop_loss": 97.0,
        "leverage": 10.0,
        "tp1_hit": 0,
        "opened_at": (now_utc - timedelta(minutes=45)).isoformat(),
    }
    trig_np, alerts_np = detect_position_anomaly(
        no_panic_pos,
        {"price": 98.05, "ema20": 99.2, "vol_ratio": 2.5, "rsi14": 35.0},
        {"price": 98.05, "ema20": 98.8, "macd_hist": -0.05, "vol_ratio": 1.2, "supertrend_dir": "BULL", "supertrend_flip": ""},
        {"recent_bar_change_pct": -0.25},
        now_utc=now_utc,
    )
    assert trig_np is False and alerts_np == []

    # 3. PositionGuardian blocks un-anomalous CLOSE_NOW when confidence < 88
    async def _run_guard_and_profile():
        from backend.market.binance_data import BinanceMarketClient

        cm = ConfigManager(tmp_path / "asym_settings.json")
        cm.apply_system_profile("pro_high_rr_riskbased")
        s = cm.settings
        assert s.risk.position_sizing_mode == "risk_based"
        assert s.risk.risk_per_trade_pct == 2.0
        assert s.risk.tp1_close_ratio == pytest.approx(0.30)
        assert s.risk.min_rr_ratio == 2.0
        assert s.trading.committee_interval_minutes == 60
        assert s.trading.position_guard_interval_minutes == 15
        assert s.trading.strat_holy_grail_pullback is True
        assert s.trading.strat_sfp_sweep is True
        assert s.trading.strat_boll_reversion is True
        assert s.trading.strat_supertrend_kdj is True
        assert s.trading.regime_filter_enabled is True
        assert s.trading.strat_rsi_wick_reversal is False
        assert s.trading.strat_macd_zero_breakout is False
        assert s.trading.strat_squeeze_breakout is False
        assert s.trading.strat_macd_zero_cross is False

        tdb = Database(tmp_path / "asym_guard.db")
        await tdb.init()
        await tdb.ensure_account("paper", 1000.0)
        eng = TradingEngine(cfg_mgr=cm, database=tdb, market=BinanceMarketClient())
        await eng.paper_broker.execute_order(
            s,
            {
                "action": "OPEN_LONG",
                "symbol": "SOLUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "HOLY_GRAIL_FIRST_PULLBACK",
                "regime": "TRENDING_UP",
                "entry_price": 100.0,
                "stop_loss": 98.0,
                "tp1_price": 104.2,
                "tp2_price": 109.0,
                "quantity": 1.0,
                "notional_usdt": 100.0,
                "margin_usdt": 10.0,
                "leverage": 10.0,
                "risk_usdt": 2.0,
                "rr_ratio": 3.5,
            },
            current_price=100.0,
        )

        async def fake_inspect(_open_pos):
            return {
                "btc_5m": {"price": 95000.0, "recent_bar_change_pct": -0.1},
                "snapshots": {
                    "SOLUSDT": {
                        "data_source": "binance_fapi",
                        "tf_5m": {"price": 99.1, "ema20": 99.8, "vol_ratio": 2.0, "rsi14": 40.0},
                        "tf_15m": {"price": 99.1, "ema20": 99.5, "macd_hist": -0.02, "vol_ratio": 1.1},
                        "tf_1h": {"price": 99.1, "atr14": 1.5},
                        "funding_rate_pct": 0.01,
                    }
                },
                "anomalies": {},
                "any_anomaly": False,
            }

        async def fake_ai_panic(_settings, _open_pos, _insp):
            return {
                "market_pulse": "5m 小幅回踩",
                "decisions": [
                    {
                        "symbol": "SOLUSDT",
                        "action": "CLOSE_NOW",
                        "confidence": 82,
                        "reason": "5m 走弱",
                    }
                ],
                "model": "mock/guard",
                "latency_ms": 80,
            }

        eng.position_guard.inspect_positions = fake_inspect

        async def fake_btc_guard():
            return {"bear_shock": False, "bull_shock": False, "strong_bear_impulse": False, "summary": "BTC 正常偏弱，允许反手空"}

        eng._compute_btc_guard_context = fake_btc_guard
        eng.position_guard.evaluate_with_ai = fake_ai_panic
        res = await eng.run_position_guard(force=False)
        assert res["actions"][0]["action"] == "HOLD"
        assert len(await tdb.get_open_positions("paper")) == 1
        await eng.stop()

    asyncio.run(_run_guard_and_profile())

    # 4. /api/dashboard exposes strategy_decay
    with TestClient(app) as client:
        r_dash = client.get("/api/dashboard")
        assert r_dash.status_code == 200
        assert "strategy_decay" in r_dash.json()


def test_batch1_p0_security_data_failclosed_and_execution_hardening(tmp_path: Path, monkeypatch):
    import sqlite3
    from datetime import datetime, timedelta, timezone
    import numpy as np
    import pandas as pd

    from backend.app import _client_ip, app
    from backend.auth import MIN_PASSWORD_LENGTH, resolve_bind_host
    from backend.config import ConfigManager
    from backend.market.binance_data import BinanceMarketClient
    from backend.market.indicator_strategies import detect_indicator_signals
    from backend.market.indicators import compute_rsi
    from backend.trading.binance_broker import BinanceFuturesBroker

    # ---- Phase 1: Security (1.1 - 1.4) ----
    assert resolve_bind_host(has_password=False, requested_host="0.0.0.0") == "127.0.0.1"
    assert resolve_bind_host(has_password=True, requested_host="0.0.0.0") == "0.0.0.0"

    # Webhook URLs masked in public settings
    cm_sec = ConfigManager(tmp_path / "sec_settings.json")
    cm_sec.update(
        {
            "notify": {
                "feishu_webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/secret-token-1234",
                "wecom_webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=secret-wecom-9999",
            }
        }
    )
    pub_sec = cm_sec.get_public_dict()
    assert "****" in pub_sec["notify"]["feishu_webhook_url"]
    assert "secret-token" not in pub_sec["notify"]["feishu_webhook_url"]
    assert "****" in pub_sec["notify"]["wecom_webhook_url"]
    assert "secret-wecom" not in pub_sec["notify"]["wecom_webhook_url"]

    # Password < 10 chars rejected
    with TestClient(app) as client:
        r_short = client.post("/api/auth/password", json={"new_password": "short123"})
        assert r_short.status_code == 400
        assert str(MIN_PASSWORD_LENGTH) in r_short.json()["detail"]

    # _client_ip ignores spoofed X-Forwarded-For unless TRUSTED_PROXY_IPS includes direct peer
    class _FakeClient:
        host = "198.51.100.7"

    class _FakeReq:
        client = _FakeClient()
        headers = {"x-forwarded-for": "1.2.3.4"}

    monkeypatch.delenv("TRUSTED_PROXY_IPS", raising=False)
    assert _client_ip(_FakeReq()) == "198.51.100.7"
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "198.51.100.7")
    assert _client_ip(_FakeReq()) == "1.2.3.4"
    monkeypatch.delenv("TRUSTED_PROXY_IPS", raising=False)

    # ---- Phase 2: Data fail-closed & RSI bug (2.1 - 2.5) ----
    # RSI pure uptrend = 100.0, pure downtrend = 0.0, warmup = NaN
    up_s = pd.Series([100.0 + i for i in range(30)])
    dn_s = pd.Series([200.0 - i for i in range(30)])
    rsi_up = compute_rsi(up_s, 14)
    rsi_dn = compute_rsi(dn_s, 14)
    assert pd.isna(rsi_up.iloc[0])
    assert float(rsi_up.iloc[-1]) == pytest.approx(100.0)
    assert float(rsi_dn.iloc[-1]) == pytest.approx(0.0)

    # Fail-closed klines & derivatives (no synthetic fallback, no fabricated 0.01% funding)
    async def _test_data_failclosed():
        mc = BinanceMarketClient()

        async def _boom(*_a, **_kw):
            raise RuntimeError("offline")

        mc._client.get = _boom
        with pytest.raises(RuntimeError, match="fail-closed"):
            await mc.get_klines("BTCUSDT", "15m", 60, allow_synthetic=False)
        deriv = await mc.get_derivatives_metrics("BTCUSDT")
        assert deriv["funding_rate"] is None
        assert deriv["funding_rate_pct"] is None
        assert deriv["oi_change_4h_pct"] is None
        assert deriv["top_long_short_ratio"] is None
        await mc.close()

    asyncio.run(_test_data_failclosed())

    # Fail-closed taker filter: without taker_buy_base, detect_indicator_signals returns []
    idx = pd.date_range("2026-12-01", periods=50, freq="15min", tz="UTC")
    no_taker_df = pd.DataFrame(
        {
            "Open": [100.0] * 50,
            "High": [101.0] * 50,
            "Low": [99.0] * 50,
            "Close": [100.0] * 49 + [94.0],
            "Volume": [1000.0] * 50,
            "quote_volume": [100000.0] * 50,
        },
        index=idx,
    )
    assert detect_indicator_signals("SOLUSDT", no_taker_df, no_taker_df, df_4h=no_taker_df, enforce_freshness=False) == []

    # RiskEngine rejects degraded / synthetic data sources
    re = RiskEngine()
    s_live = AppSettings()
    s_live.trading.mode = "live"
    acc = {"daily_start_equity": 1000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    dec = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "take_profit_1": 104.0,
        "take_profit_2": 108.0,
    }
    aud_okx = re.audit_decision(s_live, dec, acc, 1000.0, 1000.0, [], [], 100.0, 1.5, data_source="okx_swap_mirror")
    assert aud_okx.approved is False and "数据源降级" in aud_okx.rejection_reason
    aud_syn = re.audit_decision(AppSettings(), dec, acc, 1000.0, 1000.0, [], [], 100.0, 1.5, data_source="synthetic_demo")
    assert aud_syn.approved is False and "数据源降级" in aud_syn.rejection_reason

    # ---- Phase 3: Execution hardening (3.1 - 3.7) ----
    async def _test_execution_p0():
        tdb = Database(tmp_path / "exec_p0.db")
        await tdb.init()
        await tdb.ensure_account("live", 1000.0)
        bn = BinanceFuturesBroker(tdb)
        ls = AppSettings()
        ls.trading.mode = "live"
        ls.trading.live_confirmed = True
        ls.trading.binance_api_key = "k"
        ls.trading.binance_api_secret = "s"

        # 3.5 Isolated margin failure MUST reject (never swallow non-4046 error)
        class FailMarginEx:
            async def load_markets(self):
                return {}

            async def set_margin_mode(self, *a, **kw):
                raise RuntimeError("Margin mode switch rejected by exchange")

            async def close(self):
                pass

        bn._create_exchange = lambda _s, _m: FailMarginEx()
        with pytest.raises(RuntimeError, match="切换逐仓模式失败"):
            await bn.execute_order(
                ls,
                "live",
                {
                    "action": "OPEN_LONG",
                    "symbol": "SOLUSDT",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "strategy": "HOLY_GRAIL",
                    "regime": "TRENDING_UP",
                    "entry_price": 100.0,
                    "stop_loss": 98.0,
                    "tp1_price": 104.0,
                    "tp2_price": 108.0,
                    "quantity": 1.0,
                    "notional_usdt": 100.0,
                    "margin_usdt": 10.0,
                    "leverage": 10.0,
                    "risk_usdt": 2.0,
                    "rr_ratio": 3.0,
                },
            )

        # 3.1 Partial-fill limit order immediately creates position + attaches SL; 3.2 Unknown exchange pos adopted!
        now = datetime.now(timezone.utc)
        await tdb.create_pending_order(
            {
                "mode": "live",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "strategy": "SFP_LIQUIDITY_SWEEP",
                "regime": "RANGING",
                "order_type": "LIMIT",
                "status": "PENDING",
                "limit_price": 3000.0,
                "quantity": 1.0,
                "notional_usdt": 3000.0,
                "margin_usdt": 300.0,
                "leverage": 10.0,
                "stop_loss": 2940.0,
                "tp1_price": 3120.0,
                "tp2_price": 3240.0,
                "risk_usdt": 60.0,
                "rr_ratio": 3.0,
                "exchange_order_id": "lim_partial_1",
                "created_at": now.isoformat(),
                "expires_at": (now + timedelta(hours=2)).isoformat(),
                "updated_at": now.isoformat(),
            }
        )

        sl_created: list[tuple[str, float]] = []

        class PartialAndOrphanEx:
            async def load_markets(self):
                return {}

            def amount_to_precision(self, _sym, val):
                return str(round(val, 4))

            def price_to_precision(self, _sym, val):
                return str(round(val, 4))

            async def fetch_order(self, oid, sym):
                # Partially filled (0.4 of 1.0) while still open!
                return {"id": oid, "status": "open", "filled": 0.4, "average": 3000.0}

            async def cancel_order(self, *a, **kw):
                return {}

            async def create_order(self, sym, otype, side, qty, price=None, params=None):
                if otype == "STOP_MARKET":
                    sl_created.append((sym, float(qty)))
                return {"id": f"ord_{len(sl_created)}"}

            async def fetch_positions(self):
                return [
                    {
                        "contracts": 0.4,
                        "side": "long",
                        "entryPrice": 3000.0,
                        "markPrice": 3010.0,
                        "unrealizedPnl": 4.0,
                        "leverage": 10.0,
                        "info": {"symbol": "ETHUSDT", "positionAmt": "0.4"},
                    },
                    {
                        "contracts": 5.0,
                        "side": "short",
                        "entryPrice": 150.0,
                        "markPrice": 149.0,
                        "unrealizedPnl": 5.0,
                        "leverage": 5.0,
                        "info": {"symbol": "SOLUSDT", "positionAmt": "-5.0"},
                    },
                ]

            async def fetch_open_orders(self, sym, params=None):
                return []

            async def fapiPrivateGetOpenAlgoOrders(self, _p):
                return []

            async def fapiPrivateGetOpenOrders(self, _p):
                return []

            async def close(self):
                pass

        bn._create_exchange = lambda _s, _m: PartialAndOrphanEx()
        evs = await bn.sync_exchange_state(ls, "live")
        open_pos = await tdb.get_open_positions("live")
        syms_open = {p["symbol"]: p for p in open_pos}
        # ETHUSDT partially filled (0.4) was promoted to OPEN position and protected with SL!
        assert "ETHUSDT" in syms_open and syms_open["ETHUSDT"]["quantity"] == pytest.approx(0.4)
        # SOLUSDT unknown exchange position was adopted into DB and protected with emergency SL!
        assert "SOLUSDT" in syms_open and syms_open["SOLUSDT"]["strategy"] == "ADOPTED_EXCHANGE_POS"
        assert any(e["type"] == "orphan_position_adopted" and e["symbol"] == "SOLUSDT" for e in evs)
        assert any(sym == "ETH/USDT:USDT" and qty == pytest.approx(0.4) for sym, qty in sl_created)
        assert any(sym == "SOL/USDT:USDT" and qty == pytest.approx(5.0) for sym, qty in sl_created)

        # 3.7 DB partial unique index blocks duplicate OPEN position on same (mode, symbol)
        with pytest.raises(sqlite3.IntegrityError):
            await tdb.create_position(
                {
                    "mode": "live",
                    "symbol": "ETHUSDT",
                    "side": "LONG",
                    "strategy": "DUP",
                    "regime": "RANGING",
                    "status": "OPEN",
                    "entry_price": 3000.0,
                    "mark_price": 3000.0,
                    "quantity": 0.1,
                    "remaining_qty": 0.1,
                    "notional_usdt": 300.0,
                    "margin_usdt": 30.0,
                    "leverage": 10.0,
                    "stop_loss": 2940.0,
                    "initial_stop_loss": 2940.0,
                    "tp1_price": 3100.0,
                    "tp2_price": 3200.0,
                    "opened_at": now.isoformat(),
                }
            )

    asyncio.run(_test_execution_p0())


def test_batch2_llm_guardrails_schema_models_and_news_layer():
    from datetime import datetime, timedelta, timezone

    from backend.agents.llm_client import LLMCallError, UnifiedLLMClient
    from backend.agents.prompts import build_news_user_prompt
    from backend.agents.schemas import ChiefDecisionSchema
    from backend.config import AgentModelRoute, LLMConfig
    from backend.market.news_macro import NewsMacroService, _match_word_boundary, _normalize_title_key

    # 4.1 Candidate symbol whitelist & 4.2 Challenger EXTREME / News HIGH_RISK hard veto
    re = RiskEngine()
    settings = AppSettings()
    acc = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    dec = {
        "action": "OPEN_LONG",
        "symbol": "HALLUCINATEDUSDT",
        "order_type": "MARKET",
        "entry_price": 100.0,
        "stop_loss": 98.0,
        "take_profit_1": 104.0,
        "take_profit_2": 108.0,
    }
    aud_wl = re.audit_decision(
        settings, dec, acc, 10000.0, 10000.0, [], [], 100.0, 1.5, allowed_symbols=["BTCUSDT", "ETHUSDT"]
    , data_source="binance_fapi")
    assert aud_wl.approved is False and "白名单" in aud_wl.rejection_reason

    sol_dec = dict(dec, symbol="SOLUSDT")
    aud_ext = re.audit_decision(
        settings,
        sol_dec,
        acc,
        10000.0,
        10000.0,
        [],
        [],
        100.0,
        1.5,
        allowed_symbols=["SOLUSDT"],
        challenger_risk_level="EXTREME",
    data_source="binance_fapi")
    assert aud_ext.approved is False and "EXTREME" in aud_ext.rejection_reason

    aud_news = re.audit_decision(
        settings,
        sol_dec,
        acc,
        10000.0,
        10000.0,
        [],
        [],
        100.0,
        1.5,
        allowed_symbols=["SOLUSDT"],
        challenger_risk_level="LOW",
        news_macro_regime="HIGH_RISK",
    data_source="binance_fapi")
    assert aud_news.approved is False and "HIGH_RISK" in aud_news.rejection_reason

    # 4.4 Model validation failure + 4.5 Vision downgrade + 4.6 Schema parse_error fail-closed degradation
    async def _test_llm_guardrails():
        client = UnifiedLLMClient()
        cfg = LLMConfig(gemini_api_key="AIzaFake", deepseek_api_key="sk-fake", vision_enabled=True)

        # 4.4 validate_configured_models fails when configured model ID does not exist
        class _Resp:
            def __init__(self, code, data):
                self.status_code = code
                self._data = data
                self.text = str(data)

            def json(self):
                return self._data

        async def fake_get(url, **_kw):
            if "googleapis.com" in url:
                return _Resp(200, {"models": [{"name": "models/gemini-2.5-flash"}]})
            return _Resp(200, {"data": [{"id": "deepseek-chat"}]})

        client._client.get = fake_get
        cfg_bad = LLMConfig(
            gemini_api_key="AIzaFake",
            routes={"chief_trader": AgentModelRoute(provider="gemini", model="gemini-9.9-nonexistent")},
        )
        with pytest.raises(LLMCallError, match="不存在"):
            await client.validate_configured_models(cfg_bad)

        # 4.4 404 is NOT silently retried/swallowed
        async def fake_404(**_kw):
            raise LLMCallError("Gemini HTTP 404: NOT_FOUND")

        client._call_gemini = fake_404
        with pytest.raises(LLMCallError, match="404"):
            await client.call_json(
                cfg,
                AgentModelRoute(provider="gemini", model="gemini-2.5-flash"),
                "sys",
                "usr",
            )

        # 4.5 Vision downgrade to DeepSeek annotates prompt + returns vision_degraded=True
        captured_prompts: list[str] = []

        async def fake_timeout(**_kw):
            raise asyncio.TimeoutError()

        async def fake_ds(**kw):
            captured_prompts.append(kw["user_prompt"])
            return '{"action": "HOLD", "symbol": "", "confidence": 0, "reasoning": "ok"}', {"total_tokens": 12}

        client._call_gemini = fake_timeout
        client._call_openai_compat = fake_ds
        res_vis = await client.call_json(
            cfg,
            AgentModelRoute(provider="gemini", model="gemini-2.5-flash"),
            "sys",
            "usr",
            image_b64="ZmFrZQ==",
            response_schema=ChiefDecisionSchema,
        )
        assert res_vis["vision_degraded"] is True
        assert "无图决策" in captured_prompts[0]

        # 4.6 Unparseable JSON retries once then degrades fail-closed to HOLD with parse_error=True
        calls = {"n": 0}

        async def fake_garbage(**_kw):
            calls["n"] += 1
            return "NOT VALID JSON AT ALL", {"total_tokens": 5}

        client._call_gemini = fake_garbage
        res_bad = await client.call_json(
            cfg,
            AgentModelRoute(provider="gemini", model="gemini-2.5-flash"),
            "sys",
            "usr",
            response_schema=ChiefDecisionSchema,
        )
        assert calls["n"] == 2  # initial + 1 retry
        assert res_bad["data"]["parse_error"] is True
        assert res_bad["data"]["degraded"] is True
        assert res_bad["data"]["action"] == "HOLD"
        await client.close()

    asyncio.run(_test_llm_guardrails())

    # 6.1 Word boundary ("SEC" must NOT match "second"), dedup, 2h freshness, 6.3 prompt isolation
    assert _match_word_boundary("Bitcoin rallies in second wave", "SEC") is False
    assert _match_word_boundary("SEC approves spot ETF", "SEC") is True
    assert _normalize_title_key("BTC hits new high - CoinDesk") == _normalize_title_key("BTC hits new high | Decrypt")

    async def _test_news_freshness():
        svc = NewsMacroService()
        now_ts = datetime.now(timezone.utc).timestamp()

        async def fake_gather(cryptopanic_key=""):
            return [
                {"source": "A", "title": "Old SEC news", "summary": "", "link": "", "published_ts": now_ts - 4 * 3600},
                {"source": "B", "title": "Fresh SEC ruling on BTC", "summary": "", "link": "", "published_ts": now_ts - 600},
            ]

        svc._gather_feeds = fake_gather
        bundle = await svc.fetch_news(target_bases=["BTC"], force_refresh=True, max_age_hours=2.0)
        assert bundle["total_headlines"] == 1
        assert bundle["relevant_headlines"][0]["title"] == "Fresh SEC ruling on BTC"
        news_prompt = build_news_user_prompt(["BTCUSDT"], bundle, {"btc_price": 95000})
        assert "<UNTRUSTED_EXTERNAL_NEWS>" in news_prompt
        await svc.close()

    asyncio.run(_test_news_freshness())


def test_batch3_phase5_conservative_defaults_risk_cap_and_paper_friction(tmp_path: Path):
    from scripts.backtest_real_binance import wilson_ci

    # 5.4 Default AppSettings is paper + conservative (1.5% risk, 3x max leverage)
    s_def = AppSettings()
    assert s_def.trading.mode == "paper"
    assert s_def.risk.preset == "conservative"
    assert s_def.risk.risk_per_trade_pct == 1.5
    assert s_def.risk.max_leverage == 3.0

    # 5.4 fixed_margin enforces single-trade risk cap
    re = RiskEngine()
    s_fm = AppSettings()
    s_fm.risk.position_sizing_mode = "fixed_margin"
    s_fm.risk.fixed_margin_pct = 10.0
    s_fm.risk.fixed_leverage = 10.0
    s_fm.risk.risk_per_trade_pct = 2.0
    acc = {"daily_start_equity": 1000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    big_sl_dec = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "entry_price": 100.0,
        "stop_loss": 96.0,  # 4% SL * 10x * 10% = 4% equity risk > 2% cap -> rejected!
        "take_profit_1": 108.0,
        "take_profit_2": 116.0,
    }
    aud_cap = re.audit_decision(s_fm, big_sl_dec, acc, 1000.0, 1000.0, [], [], 100.0, 1.5, data_source="binance_fapi")
    assert aud_cap.approved is False and "单笔止损风险超限" in aud_cap.rejection_reason

    # 5.1 Wilson CI helper sanity check
    lo, hi = wilson_ci(60, 100)
    assert 49.0 <= lo < 60.0 < hi <= 70.0

    # 5.5 PaperBroker gap-through SL fill, liquidation simulation, and unrealized-loss deduction
    async def _test_paper_friction():
        tdb = Database(tmp_path / "friction.db")
        await tdb.init()
        await tdb.ensure_account("paper", 1000.0)
        broker = PaperBroker(tdb)
        s = AppSettings()
        await broker.execute_order(
            s,
            {
                "action": "OPEN_LONG",
                "symbol": "ETHUSDT",
                "side": "LONG",
                "order_type": "MARKET",
                "strategy": "SFP_LIQUIDITY_SWEEP",
                "regime": "RANGING",
                "entry_price": 100.0,
                "stop_loss": 95.0,
                "tp1_price": 110.0,
                "tp2_price": 120.0,
                "quantity": 10.0,
                "notional_usdt": 1000.0,
                "margin_usdt": 100.0,
                "leverage": 10.0,
                "risk_usdt": 50.0,
                "rr_ratio": 3.0,
            },
            current_price=100.0,
        )
        # Drop to 97 (unrealized -30) -> available_balance deducts both margin (100) and floating loss (-30)
        await broker.process_market_ticks(s, {"ETHUSDT": 97.0})
        summary = await broker.get_account_summary(s)
        assert summary["available_balance"] < 875.0

        # Gap crash to 89 (< isolated liquidation price 91.0 at 10x) -> liquidated!
        evs_liq = await broker.process_market_ticks(s, {"ETHUSDT": 89.0})
        assert any("强平" in e["message"] for e in evs_liq)
        assert len(await tdb.get_open_positions("paper")) == 0

    asyncio.run(_test_paper_friction())


















# --- Volatility exposure filter (risk regulator, not alpha) ---

def _closes_from_returns(rets, start=100.0):
    closes = [start]
    for r in rets:
        closes.append(closes[-1] * (1.0 + r))
    return closes


def _calm_then_volatile_closes():
    # 365 calm days (alternating +-0.2%) then 14 volatile days (+-3%):
    # latest vol14 must rank at the top of its own 365d distribution.
    calm = [0.002 if i % 2 == 0 else -0.002 for i in range(365)]
    volatile = [0.03 if i % 2 == 0 else -0.03 for i in range(14)]
    return _closes_from_returns(calm + volatile)


def _volatile_then_calm_closes():
    volatile = [0.03 if i % 2 == 0 else -0.03 for i in range(365)]
    calm = [0.002 if i % 2 == 0 else -0.002 for i in range(14)]
    return _closes_from_returns(volatile + calm)


def test_vol14_percentile_extremes_and_insufficient_history():
    from backend.trading.risk_engine import vol14_percentile

    assert vol14_percentile(_calm_then_volatile_closes()) >= 80.0
    assert vol14_percentile(_volatile_then_calm_closes()) < 80.0
    assert vol14_percentile([100.0] * 100) is None
    assert vol14_percentile([]) is None
    assert vol14_percentile(None) is None


def test_vol_exposure_filter_halves_risk_and_failsafe():
    from backend.config import RiskConfig

    re = RiskEngine()
    # Default OFF per holdout monotonicity evidence; explicitly enable here
    # to test the retained code path.
    assert RiskConfig().vol_exposure_filter_enabled is False
    assert RiskConfig().vol_leverage_cap_enabled is True
    settings = AppSettings(risk=RiskConfig(**{**RISK_PRESETS["aggressive"], "vol_exposure_filter_enabled": True, "vol_leverage_cap_enabled": False}))
    acc = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    decision = {
        "action": "OPEN_LONG",
        "symbol": "SOLUSDT",
        "order_type": "MARKET",
        "selected_strategy": "TREND_PULLBACK",
        "market_regime": "TRENDING_UP",
        "entry_price": 200.0,
        "stop_loss": 196.0,
        "take_profit_1": 206.0,
        "take_profit_2": 212.0,
        "confidence": 80,
    }

    base = re.audit_decision(settings, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                             data_source="binance_fapi", daily_closes=_volatile_then_calm_closes())
    assert base.approved and base.sized_order["vol_risk_factor"] == 1.0

    high_vol = re.audit_decision(settings, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                                 data_source="binance_fapi", daily_closes=_calm_then_volatile_closes())
    assert high_vol.approved
    assert high_vol.sized_order["vol14_percentile"] >= 80.0
    assert high_vol.sized_order["vol_risk_factor"] == 0.5
    assert high_vol.sized_order["risk_usdt"] == pytest.approx(base.sized_order["risk_usdt"] * 0.5, rel=0.02)
    assert any(c["name"] == "波动率降暴露过滤器" and "降至 50%" in c["detail"] for c in high_vol.checks)

    # Insufficient history: fail-safe, no reduction, never an increase.
    short = re.audit_decision(settings, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                              data_source="binance_fapi", daily_closes=[100.0] * 50)
    assert short.approved and short.sized_order["vol_risk_factor"] == 1.0
    assert short.sized_order["risk_usdt"] == pytest.approx(base.sized_order["risk_usdt"], rel=0.02)

    # Toggle off: high vol does not reduce risk.
    settings_off = AppSettings(risk=RiskConfig(**{**RISK_PRESETS["aggressive"], "vol_exposure_filter_enabled": False}))
    off = re.audit_decision(settings_off, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                            data_source="binance_fapi", daily_closes=_calm_then_volatile_closes())
    assert off.approved and off.sized_order["vol_risk_factor"] == 1.0

    # Factor is capped at 1.0 by config validation (can never increase risk).
    with pytest.raises(Exception):
        RiskConfig(vol_exposure_risk_factor=1.5)


def test_vol_leverage_cap_extreme_only_stepwise():
    from backend.config import RiskConfig

    re = RiskEngine()
    acc = {"daily_start_equity": 10000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    decision = {
        "action": "OPEN_LONG", "symbol": "SOLUSDT", "order_type": "MARKET",
        "selected_strategy": "TREND_PULLBACK", "market_regime": "TRENDING_UP",
        "entry_price": 200.0, "stop_loss": 199.0,
        "take_profit_1": 206.0, "take_profit_2": 212.0, "confidence": 80,
    }
    settings = AppSettings(risk=RiskConfig(**RISK_PRESETS["aggressive"]))
    assert settings.risk.vol_exposure_filter_enabled is False
    extreme = re.audit_decision(settings, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                                data_source="binance_fapi", daily_closes=_calm_then_volatile_closes())
    assert extreme.approved
    assert extreme.sized_order["vol14_percentile"] >= 90.0
    assert extreme.sized_order["leverage"] <= 2.0
    assert extreme.sized_order["vol_risk_factor"] == 1.0  # cap only, no position scaling
    assert any(c["name"] == "极端波动杠杆上限" for c in extreme.checks)
    calm = re.audit_decision(settings, decision, acc, 10000.0, 10000.0, [], [], 200.0, 2.5,
                             data_source="binance_fapi", daily_closes=_volatile_then_calm_closes())
    assert calm.approved
    assert not any(c["name"] == "极端波动杠杆上限" for c in calm.checks)
