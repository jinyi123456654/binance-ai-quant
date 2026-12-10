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
                    "max_same_dir_risk_pct": 25.0,
                    "min_rr_ratio": 1.5,
                },
            }
        )
        test_db = Database(tmp_path / "guard.db")
        await test_db.init()
        await test_db.ensure_account("paper", 1000.0)
        eng = TradingEngine(cfg_mgr=cm, database=test_db)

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
                        "tf_5m": {"price": 3040.0, "ema20": 3020.0, "vol_ratio": 1.2, "rsi14": 60.0},
                        "tf_15m": {"price": 3040.0, "ema20": 3010.0, "macd_hist": 0.1, "vol_ratio": 1.1},
                        "tf_1h": {"price": 3040.0, "atr14": 25.0, "ema_alignment": "BULL", "rsi14": 58.0, "nearest_support": 2980.0, "nearest_resistance": 3120.0},
                    }
                },
                "anomalies": {"ETHUSDT": ["测试异动"]},
                "any_anomaly": True,
            }

        eng.position_guard.inspect_positions = fake_inspect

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
    )
    assert a_btc.approved is False
    assert "BTC" in a_btc.rejection_reason

    # 2. Per-symbol loss cooldown blocks re-entry on recently stopped coin
    a_cd = re.audit_decision(
        settings, base_dec, acc, 105.0, 105.0, [], [], 100.0, 1.5,
        symbol_cooldown_info={"active": True, "remaining_minutes": 180},
    )
    assert a_cd.approved is False
    assert "冷静锁" in a_cd.rejection_reason

    # 3. Funding rate crowding guard blocks LONG inside 10m pre-settlement window at +0.06%
    pre_settle = datetime(2026, 12, 9, 7, 55, tzinfo=timezone.utc)
    a_fr = re.audit_decision(
        settings, base_dec, acc, 105.0, 105.0, [], [], 100.0, 1.5,
        funding_rate_pct=0.06, now_utc=pre_settle,
    )
    assert a_fr.approved is False
    assert "费率" in a_fr.rejection_reason

    # 4. High-volatility wild coin (1H ATR = 3.8% >= 3.2%) auto-deleverages 20x -> 10x keeping 10% margin ($10.50)
    wild_dec = dict(base_dec, stop_loss=94.5, take_profit_1=108.5, take_profit_2=114.0)  # 5.5% SL safe under 10x!
    a_wild = re.audit_decision(settings, wild_dec, acc, 105.0, 105.0, [], [], 100.0, 3.8)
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

            # Clear password cleanly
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

        bn._create_exchange = lambda s, m: FailingSLExchange()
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
    audit = re.audit_decision(settings, btc_dec, acc, 108.97, 108.97, [], [], 50400.0, 350.0)
    assert audit.approved is True
    assert audit.sized_order is not None
    assert audit.sized_order["rr_ratio"] >= 1.50
    assert audit.sized_order["tp2_price"] > 53500.0
    assert any("校准" in c["name"] for c in audit.checks)


def test_indicator_strategies_boll_macd_supertrend_and_direct_execution(tmp_path: Path):
    import numpy as np
    import pandas as pd

    from backend.config import ConfigManager
    from backend.market.indicator_strategies import detect_indicator_signals, evaluate_binance_coin_intelligence
    from backend.market.indicators import summarize_timeframe
    from backend.trading.engine import TradingEngine

    def make_df(closes: list[float], lows=None, highs=None, opens=None, vols=None, taker_ratio: float = 0.62) -> pd.DataFrame:
        n = len(closes)
        idx = pd.date_range("2026-12-01", periods=n, freq="15min", tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.003
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.997
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        return pd.DataFrame(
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

    # 1. BOLL Deep Lower-Band Reversion (LONG) with strong lower wick + strong taker buy ratio
    boll_closes = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.6]
    boll_opens = boll_closes[:-1] + [94.4]
    boll_lows = [p * 0.997 for p in boll_closes[:-1]] + [92.8]
    boll_highs = [p * 1.003 for p in boll_closes[:-1]] + [94.9]
    df_boll_15m = make_df(boll_closes, lows=boll_lows, highs=boll_highs, opens=boll_opens, taker_ratio=0.64)
    df_boll_1h = make_df([100.0] * 48 + [98.5, 96.0], taker_ratio=0.58)
    sigs_boll = detect_indicator_signals("SOLUSDT", df_boll_15m, df_boll_1h)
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
    sigs_wave = detect_indicator_signals("ETHUSDT", df_macd_15m, df_macd_1h)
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
            return df_boll_15m if interval == "15m" else df_boll_1h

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
    sig_rsi = dict(sig_boll, strategy="RSI_WICK_REVERSAL", strategy_cn="RSI超卖放量针反转", confidence=84, tag="RSI超卖+针", reason="放量探底针")
    merged = summarize_symbol_confluence([sig_boll, sig_rsi])
    assert merged is not None
    assert merged["confluence_count"] == 2
    assert merged["confidence"] >= 89
    assert "2战法共振" in merged["strategy_cn"]

    # Equal opposite directions cancel out (whipsaw filter)
    sig_short = dict(sig_boll, action="OPEN_SHORT", side="SHORT", strategy="MACD_ZERO_CROSS", strategy_cn="MACD死叉")
    assert summarize_symbol_confluence([sig_boll, sig_short]) is None

    def make_df(closes: list[float], lows=None, highs=None, opens=None, vols=None, taker_ratio: float = 0.64) -> pd.DataFrame:
        n = len(closes)
        idx = pd.date_range("2026-12-01", periods=n, freq="15min", tz="UTC")
        c = np.array(closes, dtype=float)
        o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
        h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.002
        l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.998
        v = np.array(vols, dtype=float) if vols is not None else np.full(n, 1000.0)
        return pd.DataFrame(
            {"Open": o, "High": h, "Low": l, "Close": c, "Volume": v, "quote_volume": v * c, "taker_buy_base": v * taker_ratio},
            index=idx,
        )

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
            return df_single_15m if interval == "15m" else df_1h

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

        # Case C: smart_tiered + 2 RESONATING strategies (BOLL + RSI_WICK) -> Tier 1 instant auto-direct execution (NO AI delay)!
        cm.update({"trading": {"indicator_execution_mode": "smart_tiered"}})

        async def fake_klines_dual(sym: str, interval: str = "1h", limit: int = 60):
            return df_dual_15m if interval == "15m" else df_1h

        eng.market.get_klines = fake_klines_dual
        res_t1 = await eng.run_indicator_strategy_scan(force=True)
        assert res_t1["status"] == "executed"
        assert res_t1["risk_passed"] is True
        assert "2战法共振" in res_t1["strategy"]
        assert len(ai_calls) == 1  # still 1 — Tier 1 executed directly with 0 LLM tokens!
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
    assert detect_indicator_signals("SOLUSDT", df_15m_dump_cvd, df_1h_flat) == []

    # Strong 1H waterfall bear trend (ADX >= 24, price < ema20 < ema50) -> counter-trend LONG MUST be blocked!
    df_15m_good_cvd = df_15m_dump_cvd.copy()
    df_15m_good_cvd["taker_buy_base"] = 620.0
    h1_crash = np.linspace(130.0, 94.0, 50)
    df_1h_crash = pd.DataFrame(
        {"Open": h1_crash + 0.5, "High": h1_crash + 0.8, "Low": h1_crash - 0.8, "Close": h1_crash, "Volume": np.full(50, 2000.0)},
        index=idx,
    )
    assert detect_indicator_signals("SOLUSDT", df_15m_good_cvd, df_1h_crash) == []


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
    audit_btc = re.audit_decision(s, btc_dec, acc, 100.0, 100.0, [], [], 95000.0, 600.0)
    assert audit_btc.approved is False
    assert "最小下单额" in audit_btc.rejection_reason

    # Same $80 notional on SOLUSDT (min $20) passes cleanly!
    sol_dec = dict(btc_dec, symbol="SOLUSDT", entry_price=150.0, stop_loss=146.0, take_profit_1=157.0, take_profit_2=162.0)
    audit_sol = re.audit_decision(s, sol_dec, acc, 100.0, 100.0, [], [], 150.0, 2.0)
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















