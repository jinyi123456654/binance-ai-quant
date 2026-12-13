"""P0/P1 data-gate + auth + config regression tests (mocks only, no network).

Covers: worst-of-timeframes data_source, no optimistic global last_source,
freshness enforced by default, 4H-missing blocks entry signals, password
clear rejected on non-localhost bind, short env DASHBOARD_PASSWORD ignored,
legacy aggressive-default settings migration, apply_profile safe default.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fresh_end(freq: str) -> pd.Timestamp:
    """Last closed bar open time for a timeframe (age within freshness gate)."""
    now = pd.Timestamp.now(tz="UTC")
    return now.floor(freq) - pd.Timedelta(freq)


def _make_df(closes, freq, lows=None, highs=None, opens=None, taker_ratio=0.62, source=None, end=None):
    n = len(closes)
    end = end if end is not None else _fresh_end(freq)
    idx = pd.date_range(end=end, periods=n, freq=freq, tz="UTC")
    c = np.array(closes, dtype=float)
    o = np.array(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
    h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) * 1.003
    l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) * 0.997
    v = np.full(n, 1000.0)
    df = pd.DataFrame(
        {
            "Open": o, "High": h, "Low": l, "Close": c, "Volume": v,
            "quote_volume": v * c, "taker_buy_base": v * taker_ratio,
        },
        index=idx,
    )
    if source is not None:
        df.attrs["data_source"] = source
    return df


def _boll_frames(src15="binance_fapi", src1h="binance_fapi", src4h="binance_fapi", stale=False):
    """Fresh BOLL deep-break setup known to trigger BOLL_EXTREME_REVERSION."""
    closes = [100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(45)] + [99.2, 98.2, 96.5, 94.0, 94.6]
    opens = closes[:-1] + [94.4]
    lows = [p * 0.997 for p in closes[:-1]] + [92.8]
    highs = [p * 1.003 for p in closes[:-1]] + [94.9]
    shift = pd.Timedelta(days=3) if stale else pd.Timedelta(0)
    df15 = _make_df(closes, "15min", lows=lows, highs=highs, opens=opens,
                    taker_ratio=0.64, source=src15, end=_fresh_end("15min") - shift)
    df1h = _make_df([100.0] * 48 + [98.5, 96.0], "1h", taker_ratio=0.58,
                    source=src1h, end=_fresh_end("1h") - shift)
    df4h = _make_df([100.0] * 60, "4h", taker_ratio=0.55,
                    source=src4h, end=_fresh_end("4h") - shift)
    return df15, df1h, df4h


# ---------------------------------------------------------------------------
# P0-5 (a) worst-of-timeframes data_source
# ---------------------------------------------------------------------------

def test_worst_data_source_ordering():
    from backend.market.binance_data import normalize_data_source, worst_data_source

    assert worst_data_source("binance_fapi", "binance_fapi", "binance_fapi") == "binance_fapi"
    assert worst_data_source("binance_fapi", "okx_swap_mirror", "binance_fapi") == "okx_swap_mirror"
    assert worst_data_source("binance_fapi", "binance_vision", "okx_swap_mirror") in (
        "binance_vision", "okx_swap_mirror")
    assert worst_data_source("okx_swap_mirror", "synthetic_demo") == "synthetic_demo"
    assert worst_data_source("binance_fapi", None) == "unavailable"
    assert worst_data_source("binance_fapi", "") == "unavailable"
    assert worst_data_source("something_else") == "unavailable"
    assert worst_data_source() == "unavailable"
    assert normalize_data_source(" Binance_FAPI ") == "binance_fapi"
    assert normalize_data_source(None) == "unavailable"


def test_signal_data_source_is_worst_across_timeframes():
    from backend.market.indicator_strategies import detect_indicator_signals

    df15, df1h, df4h = _boll_frames(src15="binance_fapi", src1h="okx_swap_mirror", src4h="binance_fapi")
    sigs = detect_indicator_signals("SOLUSDT", df15, df1h, df_4h=df4h)
    assert sigs, "fresh BOLL setup should trigger"
    assert all(s["data_source"] == "okx_swap_mirror" for s in sigs)

    # Missing source labels -> explicit "unavailable", never None/unknown/fapi.
    df15, df1h, df4h = _boll_frames(src15=None, src1h=None, src4h=None)
    sigs = detect_indicator_signals("SOLUSDT", df15, df1h, df_4h=df4h)
    assert sigs
    assert all(s["data_source"] == "unavailable" for s in sigs)


# ---------------------------------------------------------------------------
# P0-5 (c)+(d) freshness default ON, 4H mandatory
# ---------------------------------------------------------------------------

def test_freshness_enforced_by_default_and_4h_mandatory():
    from backend.market.indicator_strategies import detect_indicator_signals

    sig = inspect.signature(detect_indicator_signals)
    assert sig.parameters["enforce_freshness"].default is True

    df15, df1h, df4h = _boll_frames()
    assert detect_indicator_signals("SOLUSDT", df15, df1h, df_4h=df4h), "fresh + 4H should trigger"

    # 4H missing / too short -> no new entry signals (no NEUTRAL pass-through)
    assert detect_indicator_signals("SOLUSDT", df15, df1h, df_4h=None) == []
    assert detect_indicator_signals("SOLUSDT", df15, df1h) == []
    assert detect_indicator_signals("SOLUSDT", df15, df1h, df_4h=df4h.tail(10)) == []

    # Stale bars -> blocked by default; explicit opt-out (backtests) still works
    s15, s1h, s4h = _boll_frames(stale=True)
    assert detect_indicator_signals("SOLUSDT", s15, s1h, df_4h=s4h) == []
    assert detect_indicator_signals(
        "SOLUSDT", s15, s1h, df_4h=s4h, enforce_freshness=False), "backtest opt-out should trigger"


# ---------------------------------------------------------------------------
# P0-5 (b) no optimistic global last_source; per-request sources
# ---------------------------------------------------------------------------

class _FakeResp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _FakeHttp:
    def __init__(self, handler):
        self._handler = handler

    async def get(self, url, params=None):
        return self._handler(url)

    async def aclose(self):
        pass


def _kline_rows(n=40):
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    return [
        [now_ms - (n - i) * 900_000, "100", "101", "99", "100.5", "10",
         now_ms, "1005", 5, "6", "603", "0"]
        for i in range(n)
    ]


def test_binance_client_last_source_never_defaults_to_fapi():
    from backend.market.binance_data import BinanceMarketClient

    async def run():
        # Fresh client: unknown, not binance_fapi
        mc = BinanceMarketClient()
        assert mc.last_source == "unavailable"

        # FAPI success -> per-request attrs source
        mc._client = _FakeHttp(lambda url: _FakeResp(200, _kline_rows()))
        df = await mc.get_klines("BTCUSDT", "15m", 40)
        assert df.attrs["data_source"] == "binance_fapi"
        await mc.close()

        # FAPI geo-blocked -> vision mirror labelled as such
        mc = BinanceMarketClient()
        mc._client = _FakeHttp(
            lambda url: _FakeResp(451, {}) if "fapi" in url else _FakeResp(200, _kline_rows()))
        df = await mc.get_klines("BTCUSDT", "15m", 40)
        assert df.attrs["data_source"] == "binance_vision"
        assert mc.last_source == "binance_vision"
        await mc.close()

        # Total failure -> raise (fail-closed) and last_source unavailable
        mc = BinanceMarketClient()

        def boom(url):
            raise RuntimeError("offline")

        mc._client = _FakeHttp(boom)
        with pytest.raises(RuntimeError, match="fail-closed"):
            await mc.get_klines("BTCUSDT", "15m", 40)
        assert mc.last_source == "unavailable"
        assert await mc.get_24h_tickers() == {}
        assert mc.last_source == "unavailable"
        await mc.close()

        # Tickers carry per-entry source
        mc = BinanceMarketClient()
        ticker = [{"symbol": "BTCUSDT", "lastPrice": "100", "priceChangePercent": "1",
                   "quoteVolume": "1000", "highPrice": "101", "lowPrice": "99"}]
        mc._client = _FakeHttp(
            lambda url: (_ for _ in ()).throw(RuntimeError("451-ish"))
            if "fapi" in url else _FakeResp(200, ticker))
        tickers = await mc.get_24h_tickers()
        assert tickers["BTCUSDT"]["data_source"] == "binance_vision"
        await mc.close()

    asyncio.run(run())


def test_screener_uses_per_request_source_not_global_last_source():
    from backend.market.screener import Top30Screener

    df = _make_df([100.0 + 0.01 * i for i in range(160)], "1h", source="okx_swap_mirror")

    class FakeMarket:
        last_source = "binance_fapi"  # lying global must be ignored

        async def get_24h_tickers(self):
            return {"BTCUSDT": {"symbol": "BTCUSDT", "price": 101.0, "change_pct": 1.0,
                                "quote_volume": 1e9, "high_24h": 102.0, "low_24h": 99.0,
                                "data_source": "binance_vision"}}

        async def get_klines(self, sym, interval="1h", limit=160):
            return df

    screener = Top30Screener(FakeMarket())  # type: ignore[arg-type]

    async def fake_universe(top_n=50, blacklist=None, force_refresh=False):
        return [{"symbol": "BTCUSDT", "base": "BTC", "name": "Bitcoin", "rank": 1,
                 "market_cap": 1e12, "fdv": 1e12, "circulating_ratio": 1.0}]

    screener.get_top_n_universe = fake_universe  # type: ignore[method-assign]
    scan = asyncio.run(screener.run_radar_scan(top_n=1, top_k=1))
    # worst(klines=okx mirror, ticker=vision mirror) — never the global fapi
    assert scan["data_source"] in ("okx_swap_mirror", "binance_vision")
    assert scan["all_scores"][0]["data_source"] == scan["data_source"]


# ---------------------------------------------------------------------------
# P0-4 password backdoor: clear rejected on non-localhost bind
# ---------------------------------------------------------------------------

def test_localhost_detection_fail_closed():
    from backend.auth import can_clear_password, is_localhost_host

    for host in ("127.0.0.1", "127.0.1.5", "::1", "[::1]", "localhost"):
        assert is_localhost_host(host), host
        assert can_clear_password(host), host
    for host in ("0.0.0.0", "::", "192.168.1.10", "example.com", "", None):
        assert not is_localhost_host(host), host
        assert not can_clear_password(host), host


def test_clear_password_rejected_on_public_bind(monkeypatch):
    from fastapi import HTTPException, Response

    import backend.app as app_mod
    from backend.auth import hash_password
    from backend.config import config_manager

    orig_hash = config_manager.settings.security.dashboard_password_hash
    orig_bind = getattr(app_mod.app.state, "bind_host", None)

    async def _noop_log(*a, **kw):
        return None

    monkeypatch.setattr(app_mod.db, "log_event", _noop_log)
    req = app_mod.PasswordUpdateRequest(current_password="correct-horse-2026", new_password="")
    fake_request = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"), headers={},
        url=SimpleNamespace(scheme="http"))
    try:
        hashed = hash_password("correct-horse-2026")
        config_manager.update({"security": {"dashboard_password_hash": hashed}})

        app_mod.app.state.bind_host = "0.0.0.0"
        with pytest.raises(HTTPException) as exc:
            asyncio.run(app_mod.update_dashboard_password(req, fake_request, Response()))
        assert exc.value.status_code == 403
        assert config_manager.settings.security.dashboard_password_hash == hashed

        app_mod.app.state.bind_host = "127.0.0.1"
        out = asyncio.run(app_mod.update_dashboard_password(req, fake_request, Response()))
        assert out["password_enabled"] is False
        assert config_manager.settings.security.dashboard_password_hash == ""
    finally:
        config_manager.update({"security": {"dashboard_password_hash": orig_hash}})
        if orig_bind is None:
            if hasattr(app_mod.app.state, "bind_host"):
                delattr(app_mod.app.state, "bind_host")
        else:
            app_mod.app.state.bind_host = orig_bind


def test_short_env_dashboard_password_ignored(tmp_path, monkeypatch, caplog):
    from backend.auth import verify_password
    from backend.config import ConfigManager

    monkeypatch.setenv("DASHBOARD_PASSWORD", "short123")
    with caplog.at_level("WARNING", logger="backend.config"):
        cm = ConfigManager(tmp_path / "settings.json")
    assert cm.settings.security.dashboard_password_hash == ""
    assert any("DASHBOARD_PASSWORD" in r.message for r in caplog.records)

    monkeypatch.setenv("DASHBOARD_PASSWORD", "long-enough-password")
    cm = ConfigManager(tmp_path / "settings2.json")
    assert verify_password("long-enough-password", cm.settings.security.dashboard_password_hash)


# ---------------------------------------------------------------------------
# P1 settings migration: legacy aggressive defaults -> conservative
# ---------------------------------------------------------------------------

def _write_settings(path: Path, risk: dict) -> None:
    path.write_text(json.dumps({"risk": risk}), encoding="utf-8")


LEGACY = {
    "preset": "aggressive",
    "risk_per_trade_pct": 3.0,
    "max_leverage": 10.0,
    "max_open_positions": 5,
    "max_same_dir_risk_pct": 10.0,
    "daily_loss_limit_pct": 8.0,
}


def test_legacy_aggressive_defaults_migrated_with_backup(tmp_path, monkeypatch, caplog):
    from backend.config import ConfigManager

    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    path = tmp_path / "settings.json"
    _write_settings(path, dict(LEGACY))
    with caplog.at_level("WARNING", logger="backend.config"):
        cm = ConfigManager(path)
    r = cm.settings.risk
    assert (r.risk_per_trade_pct, r.max_leverage, r.max_open_positions,
            r.max_same_dir_risk_pct, r.daily_loss_limit_pct) == (1.5, 3.0, 3, 4.5, 4.0)
    assert r.preset == "conservative"
    assert cm.settings.trading.mode == "paper"
    backups = list(tmp_path.glob("settings.json.bak-*"))
    assert len(backups) == 1
    assert json.loads(backups[0].read_text(encoding="utf-8"))["risk"]["max_leverage"] == 10.0
    assert any("迁移" in rec.message for rec in caplog.records)

    # Idempotent: second load does not re-migrate or add backups
    ConfigManager(path)
    assert len(list(tmp_path.glob("settings.json.bak-*"))) == 1


def test_migration_leaves_explicit_choices_untouched(tmp_path, monkeypatch, caplog):
    from backend.config import ConfigManager

    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)

    # Custom/system-profile values: untouched, loud warning only
    path = tmp_path / "custom.json"
    _write_settings(path, {**LEGACY, "preset": "custom", "risk_per_trade_pct": 2.5})
    with caplog.at_level("WARNING", logger="backend.config"):
        cm = ConfigManager(path)
    assert cm.settings.risk.max_leverage == 10.0
    assert cm.settings.risk.risk_per_trade_pct == 2.5
    assert not list(tmp_path.glob("custom.json.bak-*"))
    assert any("高于保守默认值" in rec.message for rec in caplog.records)

    # Aggressive preset but one field explicitly changed: changed field kept,
    # remaining legacy-default fields migrated, preset becomes custom
    path2 = tmp_path / "partial.json"
    _write_settings(path2, {**LEGACY, "risk_per_trade_pct": 2.0})
    cm2 = ConfigManager(path2)
    assert cm2.settings.risk.risk_per_trade_pct == 2.0
    assert cm2.settings.risk.max_leverage == 3.0
    assert cm2.settings.risk.daily_loss_limit_pct == 4.0
    assert cm2.settings.risk.preset == "custom"


# ---------------------------------------------------------------------------
# P1 apply_profile no-arg default
# ---------------------------------------------------------------------------

def test_apply_profile_default_is_equal_risk_not_10x(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "apply_profile", ROOT / "scripts" / "apply_profile.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    applied = []
    mod.config_manager = SimpleNamespace(
        apply_system_profile=lambda pid: applied.append(pid),
        settings=SimpleNamespace(trading=SimpleNamespace(mode="paper")),
    )
    monkeypatch.setattr(sys, "argv", ["apply_profile.py"])
    assert mod.main() == 0
    assert applied == ["pro_high_rr_riskbased"]
    profile = mod.SYSTEM_PROFILES[applied[0]]
    assert profile["risk"]["position_sizing_mode"] == "risk_based"


def test_risk_gate_data_source_none_default_deny_and_demo_exception():
    from backend.config import AppSettings
    from backend.trading.risk_engine import RiskEngine
    re = RiskEngine()
    acc = {"daily_start_equity": 1000.0, "consecutive_losses": 0, "cooldown_until": None, "halted_reason": None}
    dec = {"action": "OPEN_LONG", "symbol": "SOLUSDT", "order_type": "MARKET",
           "selected_strategy": "TREND_PULLBACK", "market_regime": "TRENDING_UP",
           "entry_price": 100.0, "stop_loss": 97.0, "take_profit_1": 106.0,
           "take_profit_2": 109.0, "confidence": 80, "indicator_direct": True}
    # missing source -> reject (fail-closed)
    assert re.audit_decision(AppSettings(), dec, acc, 1000.0, 1000.0, [], [], 100.0, 1.5).approved is False
    # synthetic outside demo -> reject
    assert re.audit_decision(AppSettings(), dec, acc, 1000.0, 1000.0, [], [], 100.0, 1.5,
                              data_source="synthetic_demo").approved is False
    # explicit demo in paper -> allowed past data gate
    demo = dict(dec, demo_mode=True)
    res = re.audit_decision(AppSettings(), demo, acc, 1000.0, 1000.0, [], [], 100.0, 1.5,
                            data_source="synthetic_demo")
    assert "数据源" not in (res.rejection_reason or "")
