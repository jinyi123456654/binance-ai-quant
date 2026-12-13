"""Top-30 non-stablecoin market-cap dynamic universe & L1 quantitative radar screener."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from backend.market.binance_data import BinanceMarketClient, worst_data_source
from backend.market.indicators import summarize_timeframe

logger = logging.getLogger(__name__)

STABLECOINS_AND_WRAPPED = {
    "USDT", "USDC", "FDUSD", "USDE", "DAI", "TUSD", "USDD", "PYUSD", "FRAX",
    "BUSD", "GUSD", "RLUSD", "USD1", "USDP", "EURC", "EURT", "CRVUSD", "LUSD",
    "USDS", "SUSDE", "SUSDS", "USD0", "BFUSD", "USDT0", "GHO", "AUSD", "USDY",
    "USDL", "USR", "USDF", "USDG", "CUSD", "SUSD", "ZUSD", "XUSD", "EURS",
    "WBTC", "STETH", "WSTETH", "WETH", "WEETH", "CBETH", "RETH", "WBETH",
    "CBBTC", "JITOSOL", "BNSOL", "LEO", "FIGR_HELOC", "LBTC", "SOLVBTC",
    "XAUT", "PAXG",
}

FALLBACK_TOP50: list[dict[str, Any]] = [
    {"symbol": "BTCUSDT", "base": "BTC", "name": "Bitcoin", "rank": 1, "market_cap": 1_850_000_000_000, "fdv": 1_980_000_000_000},
    {"symbol": "ETHUSDT", "base": "ETH", "name": "Ethereum", "rank": 2, "market_cap": 410_000_000_000, "fdv": 410_000_000_000},
    {"symbol": "XRPUSDT", "base": "XRP", "name": "XRP", "rank": 3, "market_cap": 135_000_000_000, "fdv": 235_000_000_000},
    {"symbol": "BNBUSDT", "base": "BNB", "name": "BNB", "rank": 4, "market_cap": 98_000_000_000, "fdv": 98_000_000_000},
    {"symbol": "SOLUSDT", "base": "SOL", "name": "Solana", "rank": 5, "market_cap": 95_000_000_000, "fdv": 118_000_000_000},
    {"symbol": "DOGEUSDT", "base": "DOGE", "name": "Dogecoin", "rank": 6, "market_cap": 52_000_000_000, "fdv": 52_000_000_000},
    {"symbol": "ADAUSDT", "base": "ADA", "name": "Cardano", "rank": 7, "market_cap": 34_000_000_000, "fdv": 43_000_000_000},
    {"symbol": "TRXUSDT", "base": "TRX", "name": "TRON", "rank": 8, "market_cap": 24_000_000_000, "fdv": 24_000_000_000},
    {"symbol": "AVAXUSDT", "base": "AVAX", "name": "Avalanche", "rank": 9, "market_cap": 17_500_000_000, "fdv": 19_000_000_000},
    {"symbol": "LINKUSDT", "base": "LINK", "name": "Chainlink", "rank": 10, "market_cap": 15_800_000_000, "fdv": 25_000_000_000},
    {"symbol": "SUIUSDT", "base": "SUI", "name": "Sui", "rank": 11, "market_cap": 13_500_000_000, "fdv": 42_000_000_000},
    {"symbol": "XLMUSDT", "base": "XLM", "name": "Stellar", "rank": 12, "market_cap": 12_800_000_000, "fdv": 21_000_000_000},
    {"symbol": "TONUSDT", "base": "TON", "name": "Toncoin", "rank": 13, "market_cap": 12_200_000_000, "fdv": 24_000_000_000},
    {"symbol": "HBARUSDT", "base": "HBAR", "name": "Hedera", "rank": 14, "market_cap": 11_500_000_000, "fdv": 15_000_000_000},
    {"symbol": "DOTUSDT", "base": "DOT", "name": "Polkadot", "rank": 15, "market_cap": 10_800_000_000, "fdv": 10_800_000_000},
    {"symbol": "BCHUSDT", "base": "BCH", "name": "Bitcoin Cash", "rank": 16, "market_cap": 9_600_000_000, "fdv": 10_200_000_000},
    {"symbol": "LTCUSDT", "base": "LTC", "name": "Litecoin", "rank": 17, "market_cap": 8_900_000_000, "fdv": 9_800_000_000},
    {"symbol": "UNIUSDT", "base": "UNI", "name": "Uniswap", "rank": 18, "market_cap": 8_200_000_000, "fdv": 13_500_000_000},
    {"symbol": "NEARUSDT", "base": "NEAR", "name": "NEAR", "rank": 19, "market_cap": 6_900_000_000, "fdv": 7_400_000_000},
    {"symbol": "APTUSDT", "base": "APT", "name": "Aptos", "rank": 20, "market_cap": 6_400_000_000, "fdv": 12_500_000_000},
    {"symbol": "ICPUSDT", "base": "ICP", "name": "Internet Computer", "rank": 21, "market_cap": 5_800_000_000, "fdv": 6_200_000_000},
    {"symbol": "AAVEUSDT", "base": "AAVE", "name": "Aave", "rank": 22, "market_cap": 5_400_000_000, "fdv": 5_700_000_000},
    {"symbol": "ETCUSDT", "base": "ETC", "name": "Ethereum Classic", "rank": 23, "market_cap": 4_600_000_000, "fdv": 6_400_000_000},
    {"symbol": "RENDERUSDT", "base": "RENDER", "name": "Render", "rank": 24, "market_cap": 4_200_000_000, "fdv": 4_400_000_000},
    {"symbol": "TAOUSDT", "base": "TAO", "name": "Bittensor", "rank": 25, "market_cap": 4_000_000_000, "fdv": 10_500_000_000},
    {"symbol": "FETUSDT", "base": "FET", "name": "ASI Alliance", "rank": 26, "market_cap": 3_700_000_000, "fdv": 4_000_000_000},
    {"symbol": "ARBUSDT", "base": "ARB", "name": "Arbitrum", "rank": 27, "market_cap": 3_500_000_000, "fdv": 8_600_000_000},
    {"symbol": "FILUSDT", "base": "FIL", "name": "Filecoin", "rank": 28, "market_cap": 3_300_000_000, "fdv": 11_000_000_000},
    {"symbol": "ATOMUSDT", "base": "ATOM", "name": "Cosmos", "rank": 29, "market_cap": 3_100_000_000, "fdv": 3_100_000_000},
    {"symbol": "INJUSDT", "base": "INJ", "name": "Injective", "rank": 30, "market_cap": 2_800_000_000, "fdv": 2_900_000_000},
    {"symbol": "OPUSDT", "base": "OP", "name": "Optimism", "rank": 31, "market_cap": 2_650_000_000, "fdv": 8_200_000_000},
    {"symbol": "VETUSDT", "base": "VET", "name": "VeChain", "rank": 32, "market_cap": 2_550_000_000, "fdv": 2_600_000_000},
    {"symbol": "ALGOUSDT", "base": "ALGO", "name": "Algorand", "rank": 33, "market_cap": 2_450_000_000, "fdv": 2_900_000_000},
    {"symbol": "STXUSDT", "base": "STX", "name": "Stacks", "rank": 34, "market_cap": 2_350_000_000, "fdv": 2_700_000_000},
    {"symbol": "IMXUSDT", "base": "IMX", "name": "Immutable", "rank": 35, "market_cap": 2_250_000_000, "fdv": 2_700_000_000},
    {"symbol": "GRTUSDT", "base": "GRT", "name": "The Graph", "rank": 36, "market_cap": 2_150_000_000, "fdv": 2_400_000_000},
    {"symbol": "SEIUSDT", "base": "SEI", "name": "Sei", "rank": 37, "market_cap": 2_050_000_000, "fdv": 4_600_000_000},
    {"symbol": "WLDUSDT", "base": "WLD", "name": "Worldcoin", "rank": 38, "market_cap": 1_950_000_000, "fdv": 18_000_000_000},
    {"symbol": "THETAUSDT", "base": "THETA", "name": "Theta Network", "rank": 39, "market_cap": 1_900_000_000, "fdv": 1_900_000_000},
    {"symbol": "TIAUSDT", "base": "TIA", "name": "Celestia", "rank": 40, "market_cap": 1_850_000_000, "fdv": 5_200_000_000},
    {"symbol": "RUNEUSDT", "base": "RUNE", "name": "THORChain", "rank": 41, "market_cap": 1_800_000_000, "fdv": 2_100_000_000},
    {"symbol": "LDOUSDT", "base": "LDO", "name": "Lido DAO", "rank": 42, "market_cap": 1_750_000_000, "fdv": 1_950_000_000},
    {"symbol": "ENAUSDT", "base": "ENA", "name": "Ethena", "rank": 43, "market_cap": 1_700_000_000, "fdv": 8_500_000_000},
    {"symbol": "ONDOUSDT", "base": "ONDO", "name": "Ondo", "rank": 44, "market_cap": 1_650_000_000, "fdv": 10_500_000_000},
    {"symbol": "JUPUSDT", "base": "JUP", "name": "Jupiter", "rank": 45, "market_cap": 1_600_000_000, "fdv": 8_000_000_000},
    {"symbol": "ARUSDT", "base": "AR", "name": "Arweave", "rank": 46, "market_cap": 1_550_000_000, "fdv": 1_550_000_000},
    {"symbol": "GALAUSDT", "base": "GALA", "name": "Gala", "rank": 47, "market_cap": 1_500_000_000, "fdv": 1_600_000_000},
    {"symbol": "SANDUSDT", "base": "SAND", "name": "The Sandbox", "rank": 48, "market_cap": 1_450_000_000, "fdv": 1_800_000_000},
    {"symbol": "PYTHUSDT", "base": "PYTH", "name": "Pyth Network", "rank": 49, "market_cap": 1_400_000_000, "fdv": 3_800_000_000},
    {"symbol": "XMRUSDT", "base": "XMR", "name": "Monero", "rank": 50, "market_cap": 3_200_000_000, "fdv": 3_200_000_000},
]


class Top30Screener:
    """Maintains dynamic Top-N (30/50/100) non-stablecoin market cap universe and runs L1 quantitative radar."""

    def __init__(self, market: BinanceMarketClient) -> None:
        self.market = market
        self._universe_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])

    async def get_top_n_universe(
        self, top_n: int = 50, blacklist: list[str] | None = None, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        now = time.time()
        blacklist_set = {s.upper() for s in (blacklist or [])}
        cached_ts, cached_list = self._universe_cache
        filtered_cache = [c for c in cached_list if c["symbol"] not in blacklist_set]
        if not force_refresh and len(filtered_cache) >= top_n and (now - cached_ts) < 21600:  # 6 hours cache
            return filtered_cache[:top_n]

        active_perps = await self.market.get_active_usdt_perpetuals()
        universe: list[dict[str, Any]] = []

        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.get(
                    "https://api.coingecko.com/api/v3/coins/markets",
                    params={
                        "vs_currency": "usd",
                        "order": "market_cap_desc",
                        "per_page": 250,
                        "page": 1,
                        "sparkline": "false",
                    },
                )
                if resp.status_code == 200:
                    rank_idx = 0
                    for coin in resp.json():
                        base = str(coin.get("symbol", "")).upper().strip()
                        if not base or base in STABLECOINS_AND_WRAPPED:
                            continue
                        sym = f"{base}USDT"
                        if active_perps and sym not in active_perps:
                            # Handle 1000-prefixed Binance perp tickers like 1000PEPEUSDT / 1000SHIBUSDT
                            alt_sym = f"1000{base}USDT"
                            if alt_sym in active_perps:
                                sym = alt_sym
                            else:
                                continue
                        rank_idx += 1
                        mcap = float(coin.get("market_cap") or 0)
                        fdv = float(coin.get("fully_diluted_valuation") or mcap or 0)
                        circ_ratio = round(mcap / fdv, 3) if fdv > 0 else 1.0
                        universe.append(
                            {
                                "symbol": sym,
                                "base": base,
                                "name": coin.get("name", base),
                                "rank": rank_idx,
                                "market_cap": mcap,
                                "fdv": fdv,
                                "circulating_ratio": circ_ratio,
                            }
                        )
                        if len(universe) >= 120:
                            break
        except Exception as exc:
            logger.warning("CoinGecko Top-N fetch failed, falling back to curated list: %s", exc)

        if len(universe) < 10:
            universe = []
            for item in FALLBACK_TOP50:
                entry = dict(item)
                mcap = entry["market_cap"]
                fdv = entry["fdv"]
                entry["circulating_ratio"] = round(mcap / fdv, 3) if fdv > 0 else 1.0
                if not active_perps or entry["symbol"] in active_perps:
                    universe.append(entry)

        self._universe_cache = (now, universe)
        return [c for c in universe if c["symbol"] not in blacklist_set][:top_n]

    async def run_radar_scan(
        self,
        top_n: int = 50,
        top_k: int = 4,
        blacklist: list[str] | None = None,
        news_mentions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """L1 quantitative radar scan across Top-N (30/50/100) universe to pick highest-opportunity Top-K coins."""
        universe = await self.get_top_n_universe(top_n=top_n, blacklist=blacklist)
        tickers = await self.market.get_24h_tickers()
        news_mentions = news_mentions or {}

        btc_ticker = tickers.get("BTCUSDT", {"price": 0.0, "change_pct": 0.0})
        btc_price = float(btc_ticker.get("price", 0.0))
        btc_chg = float(btc_ticker.get("change_pct", 0.0))

        sem = asyncio.Semaphore(10)

        async def score_coin(coin: dict[str, Any]) -> dict[str, Any]:
            sym = coin["symbol"]
            async with sem:
                df_1h = await self.market.get_klines(sym, interval="1h", limit=160)
                t = tickers.get(sym, {})
                # Per-request source only — never the client's global
                # last_source (races across concurrent symbols/timeframes).
                _srcs = [df_1h.attrs.get("data_source")]
                if t:
                    _srcs.append(t.get("data_source"))
                coin_data_source = worst_data_source(*_srcs)
                price = float(t.get("price") or (df_1h["Close"].iloc[-1] if not df_1h.empty else 0.0))
                chg = float(t.get("change_pct") or 0.0)
                qvol = float(t.get("quote_volume") or 0.0)
                if not t and len(df_1h) >= 24:
                    p24 = float(df_1h["Close"].iloc[-24])
                    chg = round((price - p24) / p24 * 100.0, 2) if p24 > 0 else 0.0
                    qvol = float(df_1h["quote_volume"].tail(24).sum())

                change_4h_pct = 0.0
                if len(df_1h) >= 5:
                    p4 = float(df_1h["Close"].iloc[-5])
                    if p4 > 0:
                        change_4h_pct = round((price - p4) / p4 * 100.0, 2)

                summary = summarize_timeframe(df_1h, "1h")
                regime = str(summary.get("regime", "RANGING"))
                ker = float(summary.get("ker14", 0.25))
                chop = float(summary.get("chop14", 50.0))
                bw_pctile = float(summary.get("bb_width_pctile", 50.0))
                sqz_on = bool(summary.get("squeeze_on", False))
                sqz_rel = bool(summary.get("squeeze_release", False))
                sfp_sig = str(summary.get("sfp_signal", "NONE"))
                cvd_div = str(summary.get("cvd_div", "NONE"))

                score = 30.0
                signals: list[str] = []

                # 1. Proximity to Support or Resistance (ideal wave entry zones)
                d_sup = abs(summary["dist_to_support_pct"])
                d_res = abs(summary["dist_to_resistance_pct"])
                if d_sup <= 1.25:
                    score += 22.0
                    signals.append(f"贴近强支撑({d_sup:.1f}%)")
                elif d_res <= 1.25:
                    score += 22.0
                    signals.append(f"贴近强压力({d_res:.1f}%)")
                elif min(d_sup, d_res) <= 2.2:
                    score += 10.0

                # 2. Volume expansion
                vr = summary["vol_ratio"]
                if vr >= 2.0:
                    score += 18.0
                    signals.append(f"放量{vr:.1f}x")
                elif vr >= 1.4:
                    score += 10.0
                    signals.append(f"温和放量{vr:.1f}x")

                # 3. Trend strength / breakout / adaptive squeeze & efficiency
                adx = summary["adx14"]
                if adx >= 28:
                    score += 12.0
                    signals.append(f"强趋势ADX={adx:.0f}")
                if sqz_rel:
                    score += 14.0
                    signals.append("布林挤压释放爆发")
                elif sqz_on and bw_pctile <= 20.0:
                    score += 12.0
                    signals.append(f"布林挤压蓄势(分位{bw_pctile:.0f}%)")
                elif bw_pctile <= 20.0:
                    score += 7.0
                    signals.append(f"低波收口(分位{bw_pctile:.0f}%)")

                if ker >= 0.35 and chop < 45.0:
                    score += 10.0
                    signals.append(f"高效率趋势(KER={ker:.2f}/CHOP={chop:.0f})")
                elif chop > 61.8 and ker < 0.20:
                    score -= 8.0
                    signals.append(f"高噪音横盘(CHOP={chop:.0f})")

                # 4. RSI extreme or momentum inflection
                rsi = summary["rsi14"]
                if rsi <= 32:
                    score += 14.0
                    signals.append(f"RSI超卖({rsi:.0f})")
                elif rsi >= 68:
                    score += 14.0
                    signals.append(f"RSI超买({rsi:.0f})")

                # 4B. Precision Indicator Triggers (BOLL deep break & MACD zero-line signals)
                bb_pct_b = float(summary.get("bb_pct_b", 0.5))
                if bb_pct_b <= -0.04:
                    score += 18.0
                    signals.append("BOLL深度破下轨")
                elif bb_pct_b >= 1.04:
                    score += 18.0
                    signals.append("BOLL深度破上轨")
                macd_st = str(summary.get("macd_state", ""))
                if macd_st in ("刚上穿0轴", "刚下穿0轴", "零轴附近金叉", "零轴附近死叉"):
                    score += 16.0
                    signals.append(f"MACD{macd_st}")
                st_flip = str(summary.get("supertrend_flip", ""))
                if st_flip:
                    score += 14.0
                    signals.append(f"SuperTrend{st_flip}")
                taker_pct = float(summary.get("taker_buy_pct", 50.0))
                if taker_pct >= 62.0:
                    score += 10.0
                    signals.append(f"主动买盘{taker_pct:.0f}%")
                elif taker_pct <= 38.0:
                    score += 10.0
                    signals.append(f"主动砸盘({taker_pct:.0f}%)")

                # 4C. Causal SFP liquidity sweep & CVD absorption divergence
                if sfp_sig == "BULL_SFP":
                    score += 14.0
                    signals.append("看涨SFP扫荡")
                elif sfp_sig == "BEAR_SFP":
                    score += 14.0
                    signals.append("看跌SFP扫荡")
                if cvd_div == "BULL":
                    score += 10.0
                    signals.append("看涨CVD背离")
                elif cvd_div == "BEAR":
                    score += 10.0
                    signals.append("看跌CVD背离")

                # 5. Candlestick pattern bonus
                if summary["patterns"]:
                    score += 14.0
                    signals.extend(summary["patterns"][:2])

                # 6. Relative strength / divergence vs BTC
                rel = chg - btc_chg
                if abs(rel) >= 3.5:
                    score += 9.0
                    signals.append(f"相对BTC{rel:+.1f}%")

                # 7. News mention boost
                mentions = news_mentions.get(coin["base"], 0)
                if mentions > 0:
                    score += min(14.0, mentions * 7.0)
                    signals.append(f"新闻热点({mentions}条)")

                # 8. Penalize extreme chaotic volatility (HIGH_VOL_CHAOS) so noisy coins don't crowd top_candidates
                if regime == "HIGH_VOL_CHAOS":
                    score -= 18.0
                    signals.append("极端混沌降权(HIGH_VOL_CHAOS)")

                turnover = (qvol / coin["market_cap"] * 100.0) if coin["market_cap"] > 0 else 0.0
                final_score = round(min(100.0, max(0.0, score)), 1)

                return {
                    "symbol": sym,
                    "base": coin["base"],
                    "name": coin["name"],
                    "rank": coin["rank"],
                    "price": price,
                    "change_24h_pct": round(chg, 2),
                    "change_4h_pct": change_4h_pct,
                    "quote_volume_24h": round(qvol, 2),
                    "market_cap": coin["market_cap"],
                    "fdv": coin["fdv"],
                    "circulating_ratio": coin["circulating_ratio"],
                    "turnover_24h_pct": round(turnover, 2),
                    "rsi14": rsi,
                    "adx14": adx,
                    "ker14": ker,
                    "chop14": chop,
                    "bb_width_pctile": bw_pctile,
                    "squeeze_on": sqz_on,
                    "squeeze_release": sqz_rel,
                    "sfp_signal": sfp_sig,
                    "cvd_div": cvd_div,
                    "regime": regime,
                    "vol_ratio": vr,
                    "ema_alignment": summary["ema_alignment"],
                    "nearest_support": summary["nearest_support"],
                    "nearest_resistance": summary["nearest_resistance"],
                    "score": final_score,
                    "data_source": coin_data_source,
                    "signals": signals or ["常规震荡观察"],
                }

        results = await asyncio.gather(*(score_coin(c) for c in universe))
        results.sort(key=lambda x: x["score"], reverse=True)

        if btc_price == 0.0:
            btc_item = next((r for r in results if r["symbol"] == "BTCUSDT"), None)
            if btc_item:
                btc_price = btc_item["price"]
                btc_chg = btc_item["change_24h_pct"]

        top_candidates = results[:top_k]
        return {
            "universe_size": len(results),
            # Worst per-coin source in this scan; empty scan = unavailable.
            "data_source": worst_data_source(*(r.get("data_source") for r in results)) if results else "unavailable",
            "btc_price": btc_price,
            "btc_change_24h": btc_chg,
            "top_candidates": top_candidates,
            "all_scores": results,
        }
