"""Binance USD-M Futures public market data client with resilient fallback for geo-restricted dev environments."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any

import httpx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BINANCE_FAPI = "https://fapi.binance.com"
BINANCE_VISION = "https://data-api.binance.vision"
OKX_API = "https://www.okx.com"


# Data-source trust ranking (higher = more trustworthy). Signal-level source is
# always the WORST source across every timeframe/request that fed the signal;
# anything unrecognised is treated as "unavailable" (fail-closed).
DATA_SOURCE_RANK: dict[str, int] = {
    "binance_fapi": 40,  # Binance USD-M futures (primary)
    "binance_vision": 20,  # Binance spot mirror
    "okx_swap_mirror": 20,  # OKX swap mirror
    "synthetic_demo": 10,
    "unavailable": 0,
}


def normalize_data_source(source: Any) -> str:
    """Normalise a raw source label; unknown/empty/None -> 'unavailable'."""
    src = str(source or "").strip().lower()
    return src if src in DATA_SOURCE_RANK else "unavailable"


def worst_data_source(*sources: Any) -> str:
    """Return the least trustworthy source among the inputs (worst wins)."""
    if not sources:
        return "unavailable"
    return min((normalize_data_source(s) for s in sources), key=lambda s: DATA_SOURCE_RANK[s])


_INTERVAL_SECONDS = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def drop_unclosed_bar(df: pd.DataFrame, interval: str, now_utc: datetime | None = None) -> pd.DataFrame:
    """Drop trailing still-forming candle so every timeframe operates strictly on closed bars."""
    if df is None or len(df) < 2:
        return df
    sec = _INTERVAL_SECONDS.get(interval)
    if not sec:
        return df
    try:
        last_ts = df.index[-1]
        if isinstance(last_ts, pd.Timestamp):
            ts_utc = last_ts.tz_convert(timezone.utc) if last_ts.tzinfo is not None else last_ts.tz_localize(timezone.utc)
            ref_now = now_utc or datetime.now(timezone.utc)
            if ref_now.tzinfo is None:
                ref_now = ref_now.replace(tzinfo=timezone.utc)
            age = (ref_now - ts_utc.to_pydatetime()).total_seconds()
            if 0.0 <= age < (sec - 5.0):
                trimmed = df.iloc[:-1].copy()
                trimmed.attrs.update(df.attrs)
                return trimmed
    except Exception:
        pass
    return df


class BinanceMarketClient:
    """Fetches Binance USD-M Futures klines, funding rates, OI, long/short ratios, and 24h tickers.

    Primary endpoint is Binance Futures (`fapi.binance.com`, ideal on Tokyo/Singapore VPS).
    If the server IP is geo-restricted by Binance (HTTP 451), falls back cleanly to public
    spot/swap read-only mirrors (`data-api.binance.vision` / OKX public API) or deterministic
    synthetic market data in explicit demo mode so testing and chart previews still work.
    """

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=5.0),
            headers={"User-Agent": "BinanceAIQuant/1.0"},
        )
        self._fapi_blocked_until: float = 0.0
        # Informational only (most recent completed request). Never a signal
        # source: per-request sources travel with the data (df.attrs /
        # ticker["data_source"] / metrics["source"]). Unknown = unavailable,
        # never optimistically "binance_fapi".
        self.last_source: str = "unavailable"
        self._active_futures_symbols_cache: tuple[float, set[str]] = (0.0, set())

    async def close(self) -> None:
        await self._client.aclose()

    def _fapi_available(self) -> bool:
        return time.time() >= self._fapi_blocked_until

    def _mark_fapi_blocked(self, seconds: int = 600) -> None:
        self._fapi_blocked_until = time.time() + seconds

    async def get_active_usdt_perpetuals(self) -> set[str]:
        now = time.time()
        cached_ts, cached_set = self._active_futures_symbols_cache
        if cached_set and (now - cached_ts) < 3600:
            return cached_set

        if self._fapi_available():
            try:
                resp = await self._client.get(f"{BINANCE_FAPI}/fapi/v1/exchangeInfo")
                if resp.status_code == 451:
                    self._mark_fapi_blocked()
                    logger.warning("Binance FAPI returned HTTP 451 (geo-restricted IP); using fallback feeds.")
                elif resp.status_code == 200:
                    data = resp.json()
                    syms = {
                        s["symbol"]
                        for s in data.get("symbols", [])
                        if s.get("contractType") == "PERPETUAL"
                        and s.get("quoteAsset") == "USDT"
                        and s.get("status") == "TRADING"
                    }
                    if syms:
                        self._active_futures_symbols_cache = (now, syms)
                        self.last_source = "binance_fapi"
                        return syms
            except Exception as exc:
                logger.warning("Failed to fetch Binance exchangeInfo: %s", exc)

        # Fallback: Binance Vision spot exchangeInfo (USDT pairs)
        try:
            resp = await self._client.get(f"{BINANCE_VISION}/api/v3/exchangeInfo")
            if resp.status_code == 200:
                data = resp.json()
                syms = {
                    s["symbol"]
                    for s in data.get("symbols", [])
                    if s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"
                }
                if syms:
                    self._active_futures_symbols_cache = (now, syms)
                    self.last_source = "binance_vision"
                    return syms
        except Exception:
            pass

        self.last_source = "unavailable"
        return set()

    async def get_24h_tickers(self) -> dict[str, dict[str, Any]]:
        """Returns mapping symbol -> {price, change_pct, quote_volume, high, low}."""
        if self._fapi_available():
            try:
                resp = await self._client.get(f"{BINANCE_FAPI}/fapi/v1/ticker/24hr")
                if resp.status_code == 451:
                    self._mark_fapi_blocked()
                elif resp.status_code == 200:
                    out: dict[str, dict[str, Any]] = {}
                    for item in resp.json():
                        sym = item.get("symbol", "")
                        if not sym.endswith("USDT"):
                            continue
                        out[sym] = {
                            "symbol": sym,
                            "price": float(item.get("lastPrice", 0) or 0),
                            "change_pct": float(item.get("priceChangePercent", 0) or 0),
                            "quote_volume": float(item.get("quoteVolume", 0) or 0),
                            "high_24h": float(item.get("highPrice", 0) or 0),
                            "low_24h": float(item.get("lowPrice", 0) or 0),
                            "data_source": "binance_fapi",
                        }
                    if out:
                        self.last_source = "binance_fapi"
                        return out
            except Exception as exc:
                logger.warning("Binance FAPI 24h ticker error: %s", exc)

        # Fallback: Binance Vision public spot tickers (exact Binance liquidity prices)
        try:
            resp = await self._client.get(f"{BINANCE_VISION}/api/v3/ticker/24hr")
            if resp.status_code == 200:
                out = {}
                for item in resp.json():
                    sym = item.get("symbol", "")
                    if not sym.endswith("USDT"):
                        continue
                    out[sym] = {
                        "symbol": sym,
                        "price": float(item.get("lastPrice", 0) or 0),
                        "change_pct": float(item.get("priceChangePercent", 0) or 0),
                        "quote_volume": float(item.get("quoteVolume", 0) or 0),
                        "high_24h": float(item.get("highPrice", 0) or 0),
                        "low_24h": float(item.get("lowPrice", 0) or 0),
                        "data_source": "binance_vision",
                    }
                if out:
                    self.last_source = "binance_vision"
                    return out
        except Exception as exc:
            logger.warning("Binance Vision 24h ticker error: %s", exc)

        # Fallback: OKX SWAP tickers
        try:
            resp = await self._client.get(f"{OKX_API}/api/v5/market/tickers", params={"instType": "SWAP"})
            if resp.status_code == 200:
                out = {}
                for item in resp.json().get("data", []):
                    inst = item.get("instId", "")
                    if not inst.endswith("-USDT-SWAP"):
                        continue
                    base = inst.split("-")[0]
                    sym = f"{base}USDT"
                    last = float(item.get("last", 0) or 0)
                    open24 = float(item.get("open24h", 0) or last or 1)
                    chg = ((last - open24) / open24 * 100.0) if open24 else 0.0
                    out[sym] = {
                        "symbol": sym,
                        "price": last,
                        "change_pct": round(chg, 2),
                        "quote_volume": float(item.get("volCcy24h", 0) or 0) * last,
                        "high_24h": float(item.get("high24h", 0) or last),
                        "low_24h": float(item.get("low24h", 0) or last),
                        "data_source": "okx_swap_mirror",
                    }
                if out:
                    self.last_source = "okx_swap_mirror"
                    return out
        except Exception as exc:
            logger.warning("OKX SWAP ticker error: %s", exc)

        self.last_source = "unavailable"
        return {}

    async def get_klines(
        self,
        symbol: str,
        interval: str = "1h",
        limit: int = 120,
        allow_synthetic: bool = False,
        drop_unclosed: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV DataFrame indexed by UTC DatetimeIndex. Fail-closed unless allow_synthetic=True."""
        raw: list[Any] = []
        source_used = "unavailable"
        if self._fapi_available():
            try:
                resp = await self._client.get(
                    f"{BINANCE_FAPI}/fapi/v1/klines",
                    params={"symbol": symbol, "interval": interval, "limit": limit},
                )
                if resp.status_code == 451:
                    self._mark_fapi_blocked()
                elif resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, list) and payload:
                        raw = payload
                        source_used = "binance_fapi"
                        self.last_source = source_used
            except Exception as exc:
                logger.warning("FAPI klines error (%s %s): %s", symbol, interval, exc)

        if not raw:
            try:
                resp = await self._client.get(
                    f"{BINANCE_VISION}/api/v3/klines",
                    params={"symbol": symbol, "interval": interval, "limit": limit},
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    if isinstance(payload, list) and payload:
                        raw = payload
                        source_used = "binance_vision"
                        self.last_source = source_used
            except Exception as exc:
                logger.warning("Binance Vision klines error (%s %s): %s", symbol, interval, exc)

        if raw:
            df = pd.DataFrame(
                raw,
                columns=[
                    "open_time",
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                    "close_time",
                    "quote_volume",
                    "trades",
                    "taker_buy_base",
                    "taker_buy_quote",
                    "ignore",
                ],
            )
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
            df = df.set_index("timestamp")
            for col in ["Open", "High", "Low", "Close", "Volume", "quote_volume", "taker_buy_base"]:
                df[col] = df[col].astype(float)
            out = df[["Open", "High", "Low", "Close", "Volume", "quote_volume", "taker_buy_base"]]
            out.attrs["data_source"] = source_used
            return drop_unclosed_bar(out, interval) if drop_unclosed else out

        # Fallback: OKX candles (supports 1m/5m/15m/1H/4H/1D; marked non-fapi so live trading blocks opens)
        okx_bar_map = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}
        bar = okx_bar_map.get(interval)
        base = symbol.replace("USDT", "")
        if bar:
            try:
                resp = await self._client.get(
                    f"{OKX_API}/api/v5/market/candles",
                    params={"instId": f"{base}-USDT-SWAP", "bar": bar, "limit": min(limit, 100)},
                )
                if resp.status_code == 200:
                    rows = resp.json().get("data", [])
                    if rows:
                        rows = list(reversed(rows))
                        records = [
                            {
                                "timestamp": pd.to_datetime(int(r[0]), unit="ms", utc=True),
                                "Open": float(r[1]),
                                "High": float(r[2]),
                                "Low": float(r[3]),
                                "Close": float(r[4]),
                                "Volume": float(r[5]),
                                "quote_volume": float(r[7]) if len(r) > 7 else float(r[4]) * float(r[5]),
                            }
                            for r in rows
                        ]
                        self.last_source = "okx_swap_mirror"
                        out = pd.DataFrame(records).set_index("timestamp")
                        out.attrs["data_source"] = "okx_swap_mirror"
                        return drop_unclosed_bar(out, interval) if drop_unclosed else out
            except Exception as exc:
                logger.warning("OKX candles error (%s %s): %s", symbol, interval, exc)

        if allow_synthetic:
            self.last_source = "synthetic_demo"
            syn = generate_synthetic_klines(symbol, interval=interval, limit=limit)
            syn.attrs["data_source"] = "synthetic_demo"
            return syn

        self.last_source = "unavailable"
        raise RuntimeError(f"无法获取 {symbol} {interval} 真实行情数据（fail-closed：已禁止合成数据兜底）")

    async def get_derivatives_metrics(self, symbol: str) -> dict[str, Any]:
        """Fetch Binance Futures funding rate, mark/index price, open interest, and top trader long/short ratio."""
        metrics: dict[str, Any] = {
            "symbol": symbol,
            "funding_rate": None,
            "funding_rate_pct": None,
            "next_funding_time": None,
            "mark_price": None,
            "index_price": None,
            "basis_pct": None,
            "open_interest": None,
            "open_interest_usdt": None,
            "oi_change_4h_pct": None,
            "oi_change_24h_pct": None,
            "top_long_short_ratio": None,
            "global_long_short_ratio": None,
            "source": "unavailable",
        }

        if self._fapi_available():
            try:
                prem_resp = await self._client.get(
                    f"{BINANCE_FAPI}/fapi/v1/premiumIndex", params={"symbol": symbol}
                )
                if prem_resp.status_code == 451:
                    self._mark_fapi_blocked()
                elif prem_resp.status_code == 200:
                    p = prem_resp.json()
                    mark = float(p.get("markPrice", 0) or 0)
                    idx = float(p.get("indexPrice", 0) or 0)
                    fr = float(p.get("lastFundingRate", 0) or 0)
                    metrics["mark_price"] = mark
                    metrics["index_price"] = idx
                    metrics["funding_rate"] = fr
                    metrics["funding_rate_pct"] = round(fr * 100.0, 4)
                    metrics["basis_pct"] = round(((mark - idx) / idx * 100.0), 4) if idx else 0.0
                    metrics["next_funding_time"] = p.get("nextFundingTime")
                    metrics["source"] = "binance_fapi"

                    # Open interest
                    oi_resp = await self._client.get(
                        f"{BINANCE_FAPI}/fapi/v1/openInterest", params={"symbol": symbol}
                    )
                    if oi_resp.status_code == 200:
                        oi = float(oi_resp.json().get("openInterest", 0) or 0)
                        metrics["open_interest"] = oi
                        metrics["open_interest_usdt"] = round(oi * mark, 2)

                    # OI History (1h, 25 points -> 4h and 24h delta)
                    oih_resp = await self._client.get(
                        f"{BINANCE_FAPI}/futures/data/openInterestHist",
                        params={"symbol": symbol, "period": "1h", "limit": 25},
                    )
                    if oih_resp.status_code == 200:
                        hist = oih_resp.json()
                        if len(hist) >= 5:
                            # Use coin-denominated sumOpenInterest to avoid double-counting price change
                            latest_oi = float(hist[-1].get("sumOpenInterest", 0) or 0)
                            oi_4h = float(hist[-5].get("sumOpenInterest", 0) or 0)
                            if oi_4h > 0:
                                metrics["oi_change_4h_pct"] = round((latest_oi - oi_4h) / oi_4h * 100.0, 2)
                        if len(hist) >= 24:
                            latest_oi = float(hist[-1].get("sumOpenInterest", 0) or 0)
                            oi_24h = float(hist[0].get("sumOpenInterest", 0) or 0)
                            if oi_24h > 0:
                                metrics["oi_change_24h_pct"] = round((latest_oi - oi_24h) / oi_24h * 100.0, 2)

                    # Top trader long/short ratio
                    tls_resp = await self._client.get(
                        f"{BINANCE_FAPI}/futures/data/topLongShortAccountRatio",
                        params={"symbol": symbol, "period": "1h", "limit": 1},
                    )
                    if tls_resp.status_code == 200 and tls_resp.json():
                        metrics["top_long_short_ratio"] = round(
                            float(tls_resp.json()[-1].get("longShortRatio", 1.0)), 3
                        )

                    # Global long/short ratio
                    gls_resp = await self._client.get(
                        f"{BINANCE_FAPI}/futures/data/globalLongShortAccountRatio",
                        params={"symbol": symbol, "period": "1h", "limit": 1},
                    )
                    if gls_resp.status_code == 200 and gls_resp.json():
                        metrics["global_long_short_ratio"] = round(
                            float(gls_resp.json()[-1].get("longShortRatio", 1.0)), 3
                        )
                    return metrics
            except Exception as exc:
                logger.warning("Binance FAPI derivatives error (%s): %s", symbol, exc)

        # Fallback: OKX SWAP public funding rate & OI
        base = symbol.replace("USDT", "")
        inst_id = f"{base}-USDT-SWAP"
        try:
            fr_resp = await self._client.get(
                f"{OKX_API}/api/v5/public/funding-rate", params={"instId": inst_id}
            )
            if fr_resp.status_code == 200:
                rows = fr_resp.json().get("data", [])
                if rows:
                    fr = float(rows[0].get("fundingRate", 0) or 0)
                    metrics["funding_rate"] = fr
                    metrics["funding_rate_pct"] = round(fr * 100.0, 4)
                    metrics["source"] = "okx_swap_mirror"

            oi_resp = await self._client.get(
                f"{OKX_API}/api/v5/public/open-interest", params={"instType": "SWAP", "instId": inst_id}
            )
            if oi_resp.status_code == 200:
                rows = oi_resp.json().get("data", [])
                if rows:
                    metrics["open_interest"] = float(rows[0].get("oiCcy", 0) or 0)
        except Exception:
            pass

        # Fail-closed: never fabricate fake funding/L-S/OI values when offline; leave missing fields as None
        return metrics

    async def entry_price(self, symbol: str, action: str) -> float:
        """Use a fresh USD-M offer/bid for sizing. No spot or cross-venue fallback."""
        response = await self._client.get(f"{BINANCE_FAPI}/fapi/v1/ticker/bookTicker",
                                          params={"symbol": symbol}, timeout=4)
        response.raise_for_status()
        book = response.json()
        age = time.time() - float(book.get("time") or 0) / 1000
        bid, ask = float(book["bidPrice"]), float(book["askPrice"])
        if book.get("symbol") != symbol or not -5 <= age <= 15 or not (0 < bid <= ask < math.inf):
            raise ValueError(f"{symbol} 合约盘口过期或无效")
        return ask if action == "OPEN_LONG" else bid

    async def get_mark_prices(self, symbols: list[str]) -> dict[str, float]:
        if not symbols:
            return {}
        response = await self._client.get(f"{BINANCE_FAPI}/fapi/v1/premiumIndex", timeout=5)
        response.raise_for_status()
        wanted = set(symbols)
        now = time.time()
        return {
            item["symbol"]: float(item["markPrice"])
            for item in response.json()
            if item.get("symbol") in wanted
            and -5 <= now - float(item.get("time") or 0) / 1000 <= 30
            and 0 < float(item.get("markPrice") or 0) < math.inf
        }


def generate_synthetic_klines(symbol: str, interval: str = "1h", limit: int = 120) -> pd.DataFrame:
    """Deterministic realistic OHLCV generator for offline demos and unit tests."""
    base_prices = {
        "BTCUSDT": 94500.0,
        "ETHUSDT": 3420.0,
        "SOLUSDT": 218.0,
        "BNBUSDT": 685.0,
        "XRPUSDT": 2.38,
        "DOGEUSDT": 0.36,
        "ADAUSDT": 0.94,
        "AVAXUSDT": 42.5,
        "SUIUSDT": 4.15,
        "LINKUSDT": 24.8,
    }
    seed = sum(ord(c) for c in f"{symbol}:{interval}") + int(time.time() // 3600)
    rng = np.random.default_rng(seed)
    start_price = base_prices.get(symbol, 15.0 + (seed % 80))
    step_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
    freq = step_map.get(interval, "1h")
    end_ts = pd.Timestamp.now(tz="UTC").floor(freq)
    idx = pd.date_range(end=end_ts, periods=limit, freq=freq)

    # Trend + mean-reverting swing wave so S/R levels and pullbacks look realistic
    t = np.linspace(0, 4 * math.pi, limit)
    drift = np.linspace(-0.04, 0.055, limit) + 0.025 * np.sin(t)
    noise = rng.normal(0, 0.0065, limit).cumsum() * 0.25
    closes = start_price * (1.0 + drift + noise)
    closes = np.maximum(closes, start_price * 0.2)

    opens = np.concatenate([[closes[0] * (1 - 0.002)], closes[:-1]])
    spreads = np.abs(rng.normal(0.005, 0.003, limit))
    highs = np.maximum(opens, closes) * (1.0 + spreads)
    lows = np.minimum(opens, closes) * (1.0 - spreads)
    vols = rng.lognormal(mean=8.0, sigma=0.45, size=limit)
    # Add a noticeable breakout/pullback volume spike near the tail
    vols[-3:] *= 1.85

    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": vols,
            "quote_volume": vols * closes,
        },
        index=idx,
    )


market_client = BinanceMarketClient()
