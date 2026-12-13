"""P0/P1 execution-layer regression tests (mocked exchange, no network).

Covers: idempotency closure on submit exceptions, intent WAL state machine,
deterministic SL/TP/close clientOrderIds, never-widen SL, watchdog breach
close, emergency-close honesty, fetch_positions fail-closed + empty-book
confirmation, update_stop_loss rollback, leverage fail-closed, startup
recovery, and engine order-exec-lock wrapping.
"""

from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

# httpx (notifier singleton) chokes on bracketed IPv6 entries in NO_PROXY in
# some sandboxes; these tests never touch the network.
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

import pytest

from backend.config import AppSettings, ConfigManager
from backend.database import Database
from backend.trading.binance_broker import BinanceFuturesBroker

CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,36}$")


def run(coro):
    return asyncio.run(coro)


def make_settings() -> AppSettings:
    s = AppSettings()
    s.trading.mode = "live"
    s.trading.live_confirmed = True
    s.trading.binance_api_key = "test-key"
    s.trading.binance_api_secret = "test-secret"
    return s


def sized_order(**over):
    order = {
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
    }
    order.update(over)
    return order


class FakeExchange:
    """Configurable fake ccxt binanceusdm. Handlers may be callables raising."""

    def __init__(self):
        self.created: list[dict] = []
        self.cancelled: list[tuple] = []
        self.cancel_all_calls: list[tuple] = []
        self.fetch_order_calls: list[tuple] = []
        self.fetch_positions_calls = 0
        self.deleted_orders: list[dict] = []
        # behaviour knobs
        self.entry_error: Exception | None = None
        self.sl_failures = 0  # number of STOP_MARKET failures before success
        self.sl_always_fail = False
        self.sl_fail_prices: set[float] = set()
        self.close_error: Exception | None = None
        self.close_fail_symbols: set[str] = set()
        self.leverage_error: Exception | None = None
        self.fetch_order_result = None  # dict | Exception | callable
        self.positions_seq: list = []  # list of list|Exception, consumed in order
        self.positions_default: list = []
        self.open_orders: list = []
        self.account_open_orders: list = []
        self.ticker_price = 100.0
        self.cancel_error: Exception | None = None
        self._oid = 0

    async def load_markets(self):
        return {}

    async def close(self):
        pass

    async def set_margin_mode(self, *a, **kw):
        pass

    async def set_leverage(self, lev, sym):
        if self.leverage_error:
            raise self.leverage_error

    def amount_to_precision(self, sym, val):
        return str(val)

    def price_to_precision(self, sym, val):
        return str(val)

    def market(self, sym):
        return {"limits": {"cost": {"min": 5.0}}}

    async def fetch_ticker(self, sym):
        return {"last": self.ticker_price, "mark": self.ticker_price}

    async def cancel_all_orders(self, sym, params=None):
        self.cancel_all_calls.append((sym, params))

    async def cancel_order(self, oid, sym, params=None):
        self.cancelled.append((oid, sym, params))
        if self.cancel_error:
            raise self.cancel_error
        return {"id": oid, "status": "canceled", "filled": 0.0}

    async def fetch_open_orders(self, sym, params=None):
        return list(self.open_orders)

    async def fetch_order(self, oid, sym, params=None):
        self.fetch_order_calls.append((oid, sym, params))
        result = self.fetch_order_result
        if callable(result):
            return result(oid, sym, params)
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise RuntimeError("binance -2013 Order does not exist")
        return result

    async def fetch_positions(self, symbols=None):
        self.fetch_positions_calls += 1
        if symbols:
            # verification fetch for a single symbol: honour positions_default
            return [
                p for p in self.positions_default
                if p.get("info", {}).get("symbol") in symbols
                or p.get("symbol") in symbols
                or symbols[0].split("/")[0] + "USDT" == p.get("info", {}).get("symbol")
            ]
        if self.positions_seq:
            item = self.positions_seq.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return list(self.positions_default)

    async def fapiPrivateGetOpenAlgoOrders(self, params):
        return []

    async def fapiPrivateGetOpenOrders(self, params):
        return list(self.account_open_orders)

    async def fapiPrivateDeleteAlgoOpenOrders(self, params):
        return {"code": 200}

    async def fapiPrivateDeleteOrder(self, params):
        self.deleted_orders.append(params)
        return {"orderId": params.get("orderId")}

    async def fapiPrivateGetIncome(self, params):
        return []

    async def create_order(self, sym, otype, side, qty, price=None, params=None):
        params = params or {}
        self._oid += 1
        rec = {
            "sym": sym, "type": otype, "side": side, "qty": qty,
            "price": price, "params": dict(params),
        }
        self.created.append(rec)
        if otype == "STOP_MARKET":
            stop_px = float(params.get("stopPrice") or 0.0)
            if self.sl_always_fail or stop_px in self.sl_fail_prices or self.sl_failures > 0:
                if self.sl_failures > 0:
                    self.sl_failures -= 1
                raise RuntimeError("Simulated Binance SL error")
            return {"id": f"sl{self._oid}", "status": "open"}
        if otype == "TAKE_PROFIT_MARKET":
            return {"id": f"tp{self._oid}", "status": "open"}
        if params.get("reduceOnly"):
            base = sym.split("/")[0] + "USDT"
            if self.close_error or base in self.close_fail_symbols:
                raise self.close_error or RuntimeError("close rejected")
            # reflect close in positions_default for verification fetches
            self.positions_default = [
                p for p in self.positions_default
                if p.get("info", {}).get("symbol") != base
            ]
            return {"id": f"close{self._oid}", "status": "closed", "average": self.ticker_price, "filled": qty}
        # entry order
        if self.entry_error:
            raise self.entry_error
        if otype == "limit":
            return {"id": f"entry{self._oid}", "status": "open", "filled": 0.0, "price": price}
        return {
            "id": f"entry{self._oid}", "status": "closed",
            "average": 100.0, "filled": qty,
        }


async def make_broker(tmp_path: Path, fake: FakeExchange, name="t.db"):
    db = Database(tmp_path / name)
    await db.init()
    await db.ensure_account("live", 1000.0)
    broker = BinanceFuturesBroker(db)
    broker._create_exchange = lambda s, m: fake
    return db, broker


async def seed_position(db: Database, **over) -> int:
    now = datetime.now(timezone.utc).isoformat()
    data = {
        "mode": "live", "symbol": "SOLUSDT", "side": "LONG", "strategy": "TREND",
        "regime": "UP", "status": "OPEN", "entry_price": 100.0, "mark_price": 100.0,
        "peak_price": 100.0, "quantity": 2.0, "remaining_qty": 2.0,
        "notional_usdt": 200.0, "margin_usdt": 10.0, "leverage": 20.0,
        "stop_loss": 97.0, "initial_stop_loss": 97.0, "tp1_price": 104.0,
        "tp2_price": 108.0, "risk_usdt": 6.0, "rr_ratio": 2.0,
        "exchange_order_id": "entry1", "exchange_sl_id": "sl1",
        "exchange_tp_id": "tp1", "opened_at": now,
    }
    data.update(over)
    return await db.create_position(data)


def live_pos(symbol="SOLUSDT", contracts=2.0, mark=100.0, side="long", entry=100.0):
    return {
        "symbol": symbol.replace("USDT", "/USDT:USDT"),
        "contracts": contracts, "side": side, "entryPrice": entry,
        "markPrice": mark, "unrealizedPnl": 0.0, "leverage": 20.0,
        "info": {"symbol": symbol, "positionAmt": str(contracts if side == "long" else -contracts)},
    }


# ---------------------------------------------------------------- P0-1 intents

def test_intent_insert_or_ignore_never_resets_state(tmp_path):
    async def _run():
        db = Database(tmp_path / "intent.db")
        await db.init()
        assert await db.create_order_intent("cid1", "live", "SOLUSDT", "LONG", {"a": 1}) is True
        await db.update_order_intent("cid1", "FILLED_ATTACHING_SL", exchange_order_id="ex123")
        # retry with same client id: ignored, state/exchange id preserved
        assert await db.create_order_intent("cid1", "live", "SOLUSDT", "LONG", {"a": 2}) is False
        row = await db.get_order_intent("cid1")
        assert row["status"] == "FILLED_ATTACHING_SL"
        assert row["exchange_order_id"] == "ex123"
        assert row["payload"] == {"a": 1}
        # exchange id never overwritten by a later transition
        await db.update_order_intent("cid1", "FILLED_PROTECTED", exchange_order_id="ex999")
        row = await db.get_order_intent("cid1")
        assert row["exchange_order_id"] == "ex123"
        # terminal state cannot be left or reset
        assert await db.update_order_intent("cid1", "FAILED") is False
        assert await db.update_order_intent("cid1", "PENDING_SUBMIT") is False
        assert (await db.get_order_intent("cid1"))["status"] == "FILLED_PROTECTED"

    run(_run())


def test_entry_exception_but_filled_on_exchange_proceeds_to_sl(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.entry_error = TimeoutError("request timed out")
        fake.fetch_order_result = {
            "id": "ex777", "status": "closed", "filled": 2.0, "average": 100.5,
        }
        db, broker = await make_broker(tmp_path, fake)
        res = await broker.execute_order(make_settings(), "live", sized_order(), decision_id=42)
        assert res["status"] == "submitted"
        # queried by clientOrderId, SL attached, DB position recorded
        assert fake.fetch_order_calls and fake.fetch_order_calls[0][2]["origClientOrderId"]
        assert any(c["type"] == "STOP_MARKET" for c in fake.created)
        positions = await db.get_open_positions("live")
        assert len(positions) == 1 and positions[0]["entry_price"] == 100.5
        intents = await db.get_order_intents("live")
        assert intents[0]["status"] == "FILLED_PROTECTED"
        assert intents[0]["exchange_order_id"] == "ex777"

    run(_run())


def test_entry_exception_definitively_not_found_marks_failed(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.entry_error = RuntimeError("network reset")
        fake.fetch_order_result = RuntimeError("binance -2013 Order does not exist")
        db, broker = await make_broker(tmp_path, fake)
        with pytest.raises(RuntimeError, match="network reset"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=43)
        intents = await db.get_order_intents("live")
        assert intents[0]["status"] == "FAILED"
        assert not any(c["type"] == "STOP_MARKET" for c in fake.created)
        assert await db.get_open_positions("live") == []

    run(_run())


def test_entry_exception_unknown_state_blocks_symbol_and_alerts(tmp_path, monkeypatch):
    alerts = []

    async def fake_send_alert(cfg, title, lines, color="blue"):
        alerts.append((title, lines, color))
        return {}

    from backend.notify import notifier as notifier_mod

    monkeypatch.setattr(notifier_mod.notifier, "send_alert", fake_send_alert)

    async def _run():
        fake = FakeExchange()
        fake.entry_error = TimeoutError("timeout")
        fake.fetch_order_result = RuntimeError("502 bad gateway")
        db, broker = await make_broker(tmp_path, fake)
        with pytest.raises(RuntimeError, match="状态未知"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=44)
        intents = await db.get_order_intents("live")
        assert intents[0]["status"] == "UNKNOWN_SUBMIT"  # never blindly FAILED
        assert "SOLUSDT" in broker._unresolved_symbols
        assert alerts and alerts[0][2] == "red"
        # new entries for the symbol are refused until resolved
        fake.entry_error = None
        with pytest.raises(RuntimeError, match="未决"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=45)

    run(_run())


def test_deterministic_client_ids_for_sl_tp_close(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.sl_failures = 1  # first SL attempt fails, retry must reuse id+price
        db, broker = await make_broker(tmp_path, fake)
        res = await broker.execute_order(make_settings(), "live", sized_order(), decision_id=46)
        assert res["status"] == "submitted"
        sl_calls = [c for c in fake.created if c["type"] == "STOP_MARKET"]
        assert len(sl_calls) == 2
        ids = [c["params"]["newClientOrderId"] for c in sl_calls]
        assert ids[0] == ids[1] and CLIENT_ID_RE.match(ids[0])
        assert all(c["params"]["stopPrice"] == 97.0 for c in sl_calls)  # same price, never widened
        tp_ids = [
            c["params"]["newClientOrderId"]
            for c in fake.created if c["type"] == "TAKE_PROFIT_MARKET"
        ]
        assert tp_ids and all(CLIENT_ID_RE.match(i) for i in tp_ids)
        assert len(set(tp_ids + ids[:1])) == len(tp_ids) + 1
        # derived ids are stable across calls
        assert BinanceFuturesBroker._derived_client_id("sl", "SOLUSDT", "x") == \
            BinanceFuturesBroker._derived_client_id("sl", "SOLUSDT", "x")

    run(_run())


# ------------------------------------------------------------------- P0-2 SL

def test_safe_sl_price_never_widens(tmp_path):
    fake = FakeExchange()
    broker = BinanceFuturesBroker(Database(tmp_path / "x.db"))
    # near but not breached: exact desired price (old code widened to 99.5)
    assert broker._safe_sl_price(fake, "SOL/USDT:USDT", "LONG", 99.7, 100.0) == 99.7
    assert broker._safe_sl_price(fake, "SOL/USDT:USDT", "SHORT", 100.3, 100.0) == 100.3
    # breached: raise instead of parking a wider stop beyond price
    with pytest.raises(RuntimeError, match="拒绝放宽"):
        broker._safe_sl_price(fake, "SOL/USDT:USDT", "LONG", 97.0, 96.0)
    with pytest.raises(RuntimeError, match="拒绝放宽"):
        broker._safe_sl_price(fake, "SOL/USDT:USDT", "SHORT", 103.0, 104.0)


def test_sl_failure_retries_same_price_then_emergency_close(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.sl_always_fail = True
        db, broker = await make_broker(tmp_path, fake)
        with pytest.raises(RuntimeError, match="已自动紧急市价平仓"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=47)
        sl_prices = [c["params"]["stopPrice"] for c in fake.created if c["type"] == "STOP_MARKET"]
        assert sl_prices and all(p == 97.0 for p in sl_prices)  # no 1.8% widening (98.2)
        closes = [c for c in fake.created if c["params"].get("reduceOnly")]
        assert len(closes) == 1 and CLIENT_ID_RE.match(closes[0]["params"]["newClientOrderId"])
        intents = await db.get_order_intents("live")
        assert intents[0]["status"] == "SL_FAILED_EMERGENCY_CLOSED"
        assert await db.get_open_positions("live") == []

    run(_run())


def test_emergency_close_failure_is_honest_and_recorded(tmp_path, monkeypatch):
    alerts = []

    async def fake_send_alert(cfg, title, lines, color="blue"):
        alerts.append((title, color))
        return {}

    from backend.notify import notifier as notifier_mod

    monkeypatch.setattr(notifier_mod.notifier, "send_alert", fake_send_alert)

    async def _run():
        fake = FakeExchange()
        fake.sl_always_fail = True
        fake.close_error = RuntimeError("close rejected")
        db, broker = await make_broker(tmp_path, fake)
        with pytest.raises(RuntimeError, match="紧急平仓也失败"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=48)
        intents = await db.get_order_intents("live")
        assert intents[0]["status"] == "SL_FAILED_EMERGENCY_CLOSE_FAILED"
        # DB record exists so watchdog keeps tracking the naked position
        positions = await db.get_open_positions("live")
        assert len(positions) == 1 and positions[0]["exchange_sl_id"] == ""
        assert alerts and alerts[0][1] == "red"
        events = await db.get_events(limit=5)
        assert any(e["level"] == "CRITICAL" for e in events)

    run(_run())


def test_watchdog_breached_price_closes_instead_of_widening(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = [live_pos(mark=96.0)]  # below SL 97
        fake.open_orders = []  # SL missing
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "sl_breach_emergency_close" for e in events)
        assert not any(c["type"] == "STOP_MARKET" for c in fake.created)
        assert any(c["params"].get("reduceOnly") for c in fake.created)
        row = await db.get_position(pos_id)
        assert row["status"] == "CLOSED"

    run(_run())


def test_watchdog_missing_sl_reattaches_original_price(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = [live_pos(mark=101.0)]
        fake.open_orders = [
            {"id": "tp9", "side": "sell", "type": "take_profit_market", "info": {}},
        ]
        db, broker = await make_broker(tmp_path, fake)
        await seed_position(db)
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "sl_reattached" for e in events)
        sl_calls = [c for c in fake.created if c["type"] == "STOP_MARKET"]
        assert len(sl_calls) == 1 and sl_calls[0]["params"]["stopPrice"] == 97.0
        assert CLIENT_ID_RE.match(sl_calls[0]["params"]["newClientOrderId"])

    run(_run())


def test_emergency_close_all_isolates_failures_and_cancels_entry_limits(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = [
            live_pos("BTCUSDT", contracts=0.1, mark=95000.0, entry=94000.0),
            live_pos("ETHUSDT", contracts=1.0, mark=3000.0, entry=2900.0),
        ]
        fake.close_fail_symbols = {"BTCUSDT"}
        fake.account_open_orders = [
            {"symbol": "SOLUSDT", "orderId": "lim1", "reduceOnly": False,
             "closePosition": False, "type": "LIMIT"},
            {"symbol": "BTCUSDT", "orderId": "btc_sl", "reduceOnly": True, "type": "STOP_MARKET"},
        ]
        db, broker = await make_broker(tmp_path, fake)
        await seed_position(db, symbol="BTCUSDT", entry_price=94000.0, mark_price=95000.0,
                            peak_price=95000.0, quantity=0.1, remaining_qty=0.1,
                            stop_loss=92000.0, initial_stop_loss=92000.0,
                            tp1_price=98000.0, tp2_price=102000.0)
        await seed_position(db, symbol="ETHUSDT", entry_price=2900.0, mark_price=3000.0,
                            peak_price=3000.0, quantity=1.0, remaining_qty=1.0,
                            stop_loss=2800.0, initial_stop_loss=2800.0,
                            tp1_price=3100.0, tp2_price=3300.0)
        now = datetime.now(timezone.utc)
        pend_id = await db.create_pending_order({
            "mode": "live", "symbol": "SOLUSDT", "side": "LONG", "strategy": "T",
            "regime": "UP", "order_type": "LIMIT", "status": "PENDING",
            "limit_price": 90.0, "quantity": 1.0, "notional_usdt": 90.0,
            "margin_usdt": 5.0, "leverage": 20.0, "stop_loss": 87.0,
            "tp1_price": 95.0, "tp2_price": 100.0, "risk_usdt": 3.0,
            "rr_ratio": 2.0, "exchange_order_id": "lim1",
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=1)).isoformat(),
            "updated_at": now.isoformat(),
        })
        results = await broker.emergency_close_all(make_settings(), "live")
        # ETH closed despite BTC failure; BTC reported as explicit error
        assert any(r.get("closed_qty") == 1.0 for r in results)
        assert any("error" in r and "BTC" in str(r.get("symbol")) for r in results)
        # entry limit cancelled; BTC reduceOnly SL order untouched
        assert ("lim1", "SOL/USDT:USDT", None) in fake.cancelled
        assert all(d.get("orderId") != "btc_sl" for d in fake.deleted_orders)
        # DB: failed stays OPEN, closed marked CLOSED, pending cancelled
        open_syms = {p["symbol"] for p in await db.get_open_positions("live")}
        assert open_syms == {"BTCUSDT"}
        assert (await db.get_pending_order(pend_id))["status"] == "CANCELLED"

    run(_run())


# ------------------------------------------------------------------- P0-6

def test_fetch_positions_exception_skips_reconciliation(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_seq = [RuntimeError("api down")]
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "position_fetch_failed" for e in events)
        assert (await db.get_position(pos_id))["status"] == "OPEN"
        assert fake.cancel_all_calls == []  # no order cancels on unknown state

    run(_run())


def test_empty_positions_require_confirmation_fetch(tmp_path):
    async def _run():
        # first fetch empty, confirmation fetch shows the position -> not closed
        fake = FakeExchange()
        fake.positions_seq = [[], [live_pos(mark=101.0)]]
        fake.open_orders = [
            {"id": "sl1", "side": "sell", "type": "stop_market", "info": {}},
            {"id": "tp1", "side": "sell", "type": "take_profit_market", "info": {}},
        ]
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        await broker.sync_exchange_state(make_settings(), "live")
        assert fake.fetch_positions_calls >= 2
        assert (await db.get_position(pos_id))["status"] == "OPEN"
        assert fake.cancel_all_calls == []

        # both fetches empty -> confirmed flat, position marked closed
        fake2 = FakeExchange()
        fake2.positions_seq = [[], []]
        fake2.ticker_price = 98.0
        db2, broker2 = await make_broker(tmp_path, fake2, name="t2.db")
        pos2 = await seed_position(db2)
        events = await broker2.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "position_closed" for e in events)
        assert (await db2.get_position(pos2))["status"] == "CLOSED"

    run(_run())


# --------------------------------------------------------------------- P1

def test_leverage_failure_fails_closed(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.leverage_error = RuntimeError("leverage rejected")
        db, broker = await make_broker(tmp_path, fake)
        with pytest.raises(RuntimeError, match="设置杠杆"):
            await broker.execute_order(make_settings(), "live", sized_order(), decision_id=49)
        assert fake.created == []  # no order placed at unknown leverage

    run(_run())


def test_update_stop_loss_rollback_restores_old_price(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.sl_fail_prices = {98.0}  # new tighter SL fails, old price works
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        pos = await db.get_position(pos_id)
        with pytest.raises(RuntimeError, match="已按原价恢复硬止损"):
            await broker.update_stop_loss(make_settings(), "live", pos, 98.0)
        sl_prices = [c["params"]["stopPrice"] for c in fake.created if c["type"] == "STOP_MARKET"]
        assert sl_prices[-1] == 97.0  # rolled back to original, never wider
        row = await db.get_position(pos_id)
        assert row["status"] == "OPEN" and row["stop_loss"] == 97.0

    run(_run())


def test_update_stop_loss_rollback_failure_emergency_closes(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.sl_always_fail = True
        fake.positions_default = [live_pos()]
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        pos = await db.get_position(pos_id)
        with pytest.raises(RuntimeError, match="已紧急市价平仓"):
            await broker.update_stop_loss(make_settings(), "live", pos, 98.0)
        assert any(c["params"].get("reduceOnly") for c in fake.created)
        assert (await db.get_position(pos_id))["status"] == "CLOSED"

    run(_run())


def test_update_stop_loss_rejects_widening_before_touching_exchange(tmp_path):
    async def _run():
        fake = FakeExchange()
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        pos = await db.get_position(pos_id)
        with pytest.raises(RuntimeError, match="拒绝放宽止损"):
            await broker.update_stop_loss(make_settings(), "live", pos, 95.0)
        assert fake.created == [] and fake.cancelled == []

    run(_run())


def test_cancel_pending_order_failure_leaves_pending(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.cancel_error = RuntimeError("cancel rejected")
        fake.fetch_order_result = {"id": "lim9", "status": "open", "filled": 0.0}
        db, broker = await make_broker(tmp_path, fake)
        now = datetime.now(timezone.utc)
        pend_id = await db.create_pending_order({
            "mode": "live", "symbol": "SOLUSDT", "side": "LONG", "strategy": "T",
            "regime": "UP", "order_type": "LIMIT", "status": "PENDING",
            "limit_price": 90.0, "quantity": 1.0, "notional_usdt": 90.0,
            "margin_usdt": 5.0, "leverage": 20.0, "stop_loss": 87.0,
            "tp1_price": 95.0, "tp2_price": 100.0, "risk_usdt": 3.0,
            "rr_ratio": 2.0, "exchange_order_id": "lim9",
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(hours=1)).isoformat(),
            "updated_at": now.isoformat(),
        })
        order = await db.get_pending_order(pend_id)
        with pytest.raises(RuntimeError, match="保持 PENDING"):
            await broker.cancel_pending_order(make_settings(), "live", order)
        assert (await db.get_pending_order(pend_id))["status"] == "PENDING"

        fake.cancel_error = None
        res = await broker.cancel_pending_order(make_settings(), "live", order)
        assert res["status"] == "cancelled"
        assert (await db.get_pending_order(pend_id))["status"] == "CANCELLED"

    run(_run())


# ------------------------------------------------------------- startup recovery

def _intent_payload(**over):
    payload = {
        "order_type": "MARKET", "quantity": 2.0, "entry_price": 100.0,
        "stop_loss": 97.0, "tp1_price": 104.0, "tp2_price": 108.0,
        "leverage": 20.0, "strategy": "TREND", "regime": "UP",
        "notional_usdt": 200.0, "margin_usdt": 10.0, "risk_usdt": 6.0,
        "rr_ratio": 2.0, "decision_id": 7,
    }
    payload.update(over)
    return payload


def test_recovery_filled_intent_ensures_sl_and_db_record(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = [live_pos(mark=101.0)]
        fake.fetch_order_result = {"id": "ex55", "status": "closed", "filled": 2.0, "average": 100.0}
        db, broker = await make_broker(tmp_path, fake)
        await db.create_order_intent("baq_l_SOLUSDT_L_7", "live", "SOLUSDT", "LONG", _intent_payload())
        events = await broker.recover_pending_intents(make_settings(), "live")
        assert any(e["type"] == "intent_recovery_protected" for e in events)
        assert any(c["type"] == "STOP_MARKET" and c["params"]["stopPrice"] == 97.0
                   for c in fake.created)
        positions = await db.get_open_positions("live")
        assert len(positions) == 1 and positions[0]["exchange_sl_id"]
        assert (await db.get_order_intent("baq_l_SOLUSDT_L_7"))["status"] == "FILLED_PROTECTED"

    run(_run())


def test_recovery_not_found_marks_failed_and_unknown_blocks(tmp_path):
    async def _run():
        fake = FakeExchange()
        db, broker = await make_broker(tmp_path, fake)
        await db.create_order_intent("cid_gone", "live", "SOLUSDT", "LONG", _intent_payload())
        await db.create_order_intent("cid_unknown", "live", "ETHUSDT", "LONG", _intent_payload())

        def by_client_id(oid, sym, params):
            if params["origClientOrderId"] == "cid_gone":
                raise RuntimeError("binance -2013 Order does not exist")
            raise RuntimeError("502 bad gateway")

        fake.fetch_order_result = by_client_id
        events = await broker.recover_pending_intents(make_settings(), "live")
        assert (await db.get_order_intent("cid_gone"))["status"] == "FAILED"
        assert (await db.get_order_intent("cid_unknown"))["status"] == "UNKNOWN_SUBMIT"
        assert "ETHUSDT" in broker._unresolved_symbols
        assert "SOLUSDT" not in broker._unresolved_symbols
        assert any(e["type"] == "intent_recovery_unknown" for e in events)
        # blocked symbol refuses new entries
        with pytest.raises(RuntimeError, match="未决"):
            await broker.execute_order(
                make_settings(), "live", sized_order(symbol="ETHUSDT"), decision_id=99
            )

    run(_run())


def test_recovery_resting_limit_rebuilds_pending_record(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.fetch_order_result = {"id": "lim77", "status": "open", "filled": 0.0, "price": 95.0}
        db, broker = await make_broker(tmp_path, fake)
        await db.create_order_intent(
            "cid_lim", "live", "SOLUSDT", "LONG",
            _intent_payload(order_type="LIMIT", entry_price=95.0),
        )
        events = await broker.recover_pending_intents(make_settings(), "live")
        assert any(e["type"] == "intent_recovery_pending_limit" for e in events)
        pending = await db.get_pending_orders("live")
        assert len(pending) == 1 and pending[0]["exchange_order_id"] == "lim77"
        assert (await db.get_order_intent("cid_lim"))["status"] == "PENDING_LIMIT"

    run(_run())


# ---------------------------------------------------------------- engine lock

def test_engine_wrappers_run_inside_order_exec_lock(tmp_path):
    from backend.trading.engine import TradingEngine

    async def _run():
        cm = ConfigManager(tmp_path / "settings.json")
        cm.update({"trading": {"mode": "live", "live_confirmed": True}})
        db = Database(tmp_path / "eng.db")
        await db.init()
        engine = TradingEngine(cfg_mgr=cm, database=db)
        seen = {}

        async def fake_cleanup(settings, mode):
            seen["cleanup_locked"] = engine._order_exec_lock.locked()
            return {"cleaned_count": 0, "summary": "ok"}

        async def fake_cancel(settings, mode, order):
            seen["cancel_locked"] = engine._order_exec_lock.locked()
            return {"status": "cancelled", "summary": "ok"}

        engine.binance_broker.cleanup_orphan_orders = fake_cleanup
        engine.binance_broker.cancel_pending_order = fake_cancel
        await engine.cleanup_orphan_orders_locked()
        await engine.cancel_pending_order_locked({"id": 1, "mode": "live"})
        assert seen == {"cleanup_locked": True, "cancel_locked": True}
        assert not engine._order_exec_lock.locked()

    run(_run())


def test_engine_startup_recovery_skips_paper_and_alerts_critical(tmp_path):
    from backend.trading.engine import TradingEngine

    async def _run():
        cm = ConfigManager(tmp_path / "settings2.json")
        db = Database(tmp_path / "eng2.db")
        await db.init()
        engine = TradingEngine(cfg_mgr=cm, database=db)
        calls = []

        async def fake_recover(settings, mode):
            calls.append(mode)
            return [{
                "type": "intent_recovery_unknown", "symbol": "SOLUSDT",
                "message": "unknown intent",
            }]

        alerts = []

        async def fake_alert(cfg, title, lines, color="blue"):
            alerts.append((title, color))
            return {}

        engine.binance_broker.recover_pending_intents = fake_recover
        engine.notify.send_alert = fake_alert

        # paper default: recovery not invoked
        assert cm.settings.trading.mode == "paper"
        assert await engine._startup_recovery() == []
        assert calls == []

        cm.update({"trading": {"mode": "testnet"}})
        events = await engine._startup_recovery()
        assert calls == ["testnet"]
        assert events and alerts and alerts[0][1] == "red"

    run(_run())


def test_watchdog_reattach_failure_close_not_readopted(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = [live_pos(mark=101.0)]
        fake.open_orders = [
            {"id": "tp9", "side": "sell", "type": "take_profit_market", "info": {}},
        ]
        fake.sl_always_fail = True
        db, broker = await make_broker(tmp_path, fake)
        pos_id = await seed_position(db)
        events = await broker.sync_exchange_state(make_settings(), "live")
        assert any(e["type"] == "sl_reattach_failed_emergency_close" for e in events)
        assert (await db.get_position(pos_id))["status"] == "CLOSED"
        # adoption must not resurrect the just-closed position as a phantom
        assert await db.get_open_positions("live") == []

    run(_run())


def test_recovery_filled_but_flat_on_exchange_no_phantom(tmp_path):
    async def _run():
        fake = FakeExchange()
        fake.positions_default = []  # filled then stopped out while process was down
        fake.fetch_order_result = {"id": "ex56", "status": "closed", "filled": 2.0, "average": 100.0}
        db, broker = await make_broker(tmp_path, fake)
        await db.create_order_intent("cid_flat", "live", "SOLUSDT", "LONG", _intent_payload())
        events = await broker.recover_pending_intents(make_settings(), "live")
        assert any(e["type"] == "intent_recovery_filled_closed" for e in events)
        assert not any(c["type"] == "STOP_MARKET" for c in fake.created)
        assert await db.get_open_positions("live") == []
        assert (await db.get_order_intent("cid_flat"))["status"] == "FILLED_CLOSED_ON_EXCHANGE"

    run(_run())
