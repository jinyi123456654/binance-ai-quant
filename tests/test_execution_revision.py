"""End-to-end failure fixtures; no provider credentials, exchange or LLM calls."""
import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest

from backend.config import AppSettings, ConfigManager
from backend.database import Database
from backend.trading.engine import TradingEngine
from backend.trading.paper_broker import PaperBroker
from test_p0_execution import FakeExchange, live_pos, make_broker, make_settings, seed_position, sized_order


def test_pause_during_committee_invalidates_entry(tmp_path):
    async def scenario():
        cfg = ConfigManager(tmp_path / "settings.json")
        db = Database(tmp_path / "db")
        await db.init()
        engine = TradingEngine(cfg_mgr=cfg, database=db)
        engine.committee = Mock()
        engine.committee.client.daily_token_usage.return_value = {}
        engine.market = AsyncMock()
        engine.market.entry_price.return_value = 100
        engine._get_daily_closes = AsyncMock(return_value=[])
        engine._compute_btc_guard_context = AsyncMock(return_value={})
        engine.paper_broker.execute_order = AsyncMock(return_value={"summary": "mock"})
        engine.notify = AsyncMock()
        scan = dict(top_candidates=[{"symbol": "SOLUSDT"}], btc_price=1, btc_change_24h=0, data_source="binance_fapi")
        async def convene(**kwargs):
            if invalidate:
                cfg.update({"trading": {"paused": True}})
                cfg.update({"trading": {"paused": False}})
            return dict(chief_decision=dict(action="OPEN_LONG", symbol="SOLUSDT", order_type="MARKET",
                                             stop_loss=98, take_profit_1=104, take_profit_2=106, confidence=90),
                        sym_bundles={"SOLUSDT": dict(tf_1h=dict(price=100, atr14=1), derivatives={})},
                        candidate_symbols=["SOLUSDT"], chart_paths={}, technical_reports={}, derivatives_reports={},
                        challenger_report={"overall_risk_level":"LOW"}, news_report={"macro_regime":"NORMAL"},
                        models_used={}, latency_ms=1, token_usage={})
        engine.committee.convene = convene
        for invalidate in (True, False):
            result = await engine.run_committee_cycle(precomputed_scan=scan)
            if invalidate:
                assert result["skipped"]
                engine.paper_broker.execute_order.assert_not_awaited()
            else:
                assert result["risk_passed"]
                engine.paper_broker.execute_order.assert_awaited_once()
    asyncio.run(scenario())


def test_last_fence_after_leverage_and_wal(tmp_path):
    async def scenario():
        ex = FakeExchange()
        db, broker = await make_broker(tmp_path, ex)
        broker.entry_allowed = Mock(side_effect=[True, False])
        with pytest.raises(RuntimeError, match="提交前"):
            await broker.execute_order(make_settings(), "live", sized_order(), 123)
        assert not ex.created
        assert (await db.get_order_intents("live"))[0]["status"] == "FAILED"
    asyncio.run(scenario())


@pytest.mark.parametrize("filled", [0, 0.4])
def test_close_waits_for_verified_flat(tmp_path, filled):
    async def scenario():
        ex = FakeExchange()
        ex.positions_default = [live_pos(contracts=1)]
        ex.create_order = AsyncMock(return_value={"status":"open", "filled":filled})
        db, broker = await make_broker(tmp_path, ex)
        pid = await seed_position(db)
        with pytest.raises(RuntimeError, match="归零"):
            await broker.close_symbol_market(make_settings(), "live", "SOLUSDT")
        assert (await db.get_position(pid))["status"] == "OPEN"
        assert ex.fetch_positions_calls == 2
        assert all(not params for _, params in ex.cancel_all_calls)
    asyncio.run(scenario())


@pytest.mark.parametrize("expired", [True, False])
def test_auto_cancel_timeout_retains_risk_until_proven(tmp_path, expired):
    async def scenario():
        ex = FakeExchange()
        db, broker = await make_broker(tmp_path, ex)
        res = await broker.execute_order(make_settings(), "live", sized_order(order_type="LIMIT"), 34)
        oid = res["order_id"]
        if expired:
            await db.update_pending_order(oid, expires_at=(datetime.now(timezone.utc)-timedelta(hours=1)).isoformat())
        ex.cancel_error = TimeoutError()
        ex.ticker_price = 105
        ex.fetch_order_result = {"status":"open", "filled":0}
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "cancel_failed" for e in events)
        assert (await db.get_pending_order(oid))["status"] == "PENDING"
        ex.cancel_error = None
        await broker.sync_exchange_state(make_settings(), "live")
        assert (await db.get_pending_order(oid))["status"] == "EXPIRED"
        assert (await db.get_order_intent(res["client_order_id"]))["status"] == "FAILED"
    asyncio.run(scenario())


def test_both_unknown_positions_get_processed(tmp_path):
    async def scenario():
        ex = FakeExchange()
        ex.positions_default = [live_pos(sym, mark=90) for sym in ("SOLUSDT", "ETHUSDT")]
        _, broker = await make_broker(tmp_path, ex)
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert len([ev for ev in events if ev["type"] == "orphan_position_emergency_closed"]) == 2
    asyncio.run(scenario())


def test_dual_positions_rejected(tmp_path):
    async def scenario():
        ex = FakeExchange()
        ex.positions_default = [live_pos(), live_pos(side="short")]
        _, broker = await make_broker(tmp_path, ex)
        assert await broker._fetch_live_positions(ex) is None
    asyncio.run(scenario())


@pytest.mark.parametrize("ratio,confirmed,move", [(0.10,True,True),(0.15,True,True),(0.50,False,True),(0.5,True,False)])
def test_tp1_depends_on_fill_not_manual_reduction(tmp_path, ratio, confirmed, move):
    async def scenario():
        ex = FakeExchange()
        ex.positions_default = [live_pos(mark=105, contracts=2*(1-ratio))]
        ex.open_orders = [dict(id="sl1", side="sell", type="stop_market", stopPrice=97, info={"closePosition":True})]
        ex.fetch_order_result = {"status":"closed","filled":ratio*2} if confirmed else {"status":"open","filled":0}
        db, broker = await make_broker(tmp_path, ex)
        assert not broker._covers_position(dict(type="stop_market",side="sell",stopPrice=97,amount=.01), "sell", 2)
        pid = await seed_position(db)
        settings = make_settings()
        settings.risk.auto_breakeven_after_tp1 = move
        await broker.sync_exchange_state(settings, "live")
        position = await db.get_position(pid)
        assert bool(position["tp1_hit"]) is confirmed
        assert bool(position["breakeven_moved"]) is (confirmed and move)
    asyncio.run(scenario())


def test_paper_microprofit_is_net_loss(tmp_path):
    async def scenario():
        db = Database(tmp_path / "paper.db")
        await db.init()
        broker = PaperBroker(db)
        settings = AppSettings()
        result = await broker._open_filled_position(settings, sized_order(notional_usdt=5000, margin_usdt=2500,
                                                                          leverage=2), 100, 0.0005, None)
        pid = result["position_id"]
        await broker.close_position(settings, pid, 100.08)
        account = await db.ensure_account("paper", 10000)
        assert account["wallet_balance"] == pytest.approx(9998.998)
        assert (await db.get_position(pid))["realized_pnl"] == pytest.approx(-1.002)
        assert (await db.get_lesson_by_position(pid))["outcome"] == "LOSS"
        assert account["consecutive_losses"] == 1
    asyncio.run(scenario())


def test_radar_migrates_without_inventing_source(tmp_path):
    async def scenario():
        path = tmp_path / "test.db"
        with sqlite3.connect(path) as conn:
            conn.executescript("""CREATE TABLE radar_scans(id INTEGER PRIMARY KEY,timestamp TEXT,universe_size INTEGER,
            btc_price REAL,btc_change_24h REAL,top_candidates_json TEXT,all_scores_json TEXT);
            INSERT INTO radar_scans VALUES (1,'2025',0,0,0,'[]','[]');""")
        db = Database(path)
        await db.init()
        await db.init()
        assert (await db.get_latest_radar_scan())["data_source"] == "unavailable"
        await db.save_radar_scan(1,1,0,[],[],data_source="binance_fapi")
        assert (await db.get_latest_radar_scan())["data_source"] == "binance_fapi"
    asyncio.run(scenario())


def test_income_excludes_previous_trade_and_duplicates(tmp_path):
    async def scenario():
        ex = FakeExchange()
        _, broker = await make_broker(tmp_path, ex)
        current = dict(tranId=2, incomeType="REALIZED_PNL", income="-5", time=1735689630000)
        ex.fapiPrivateGetIncome = AsyncMock(return_value=[current,current,dict(current,tranId=1,time=1735689595000,income="8")])
        data = await broker._fetch_exact_close_pnl(ex, "SOLUSDT", "2025-01-01T00:00:00+00:00")
        assert data["realized_pnl"] == -5
    asyncio.run(scenario())
