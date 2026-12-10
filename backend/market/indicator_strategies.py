"""Precision quantitative indicator strategies (BOLL extreme reversion, MACD zero-line cross/breakout, RSI wick reversal)
combined with Binance USD-M Futures derivatives intelligence (24h volume, funding rate, OI, long/short ratio)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from backend.market.indicators import _smart_round, enrich_dataframe


def _clamp_risk_dist(price: float, raw_dist: float, min_pct: float = 0.010, max_pct: float = 0.032) -> float:
    lo = price * min_pct
    hi = price * max_pct
    return float(min(max(raw_dist, lo), hi))


def detect_indicator_signals(
    symbol: str,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    enabled: dict[str, bool] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate 5 classic + crypto-pro indicator strategies on confirmed closed 15m + 1H OHLCV and return ranked setups."""
    if df_15m is None or len(df_15m) < 30 or df_1h is None or len(df_1h) < 30:
        return []

    flags = enabled or {
        "boll_reversion": True,
        "macd_zero_cross": True,
        "macd_zero_breakout": True,
        "rsi_wick_reversal": True,
        "supertrend_kdj": True,
    }

    # Anti-fakeout Closed-Candle Guard: if the last 15m bar is still forming (< 14.5m old),
    # evaluate indicator signals strictly on the latest CONFIRMED CLOSED 15m candle while validating against live price.
    live_price = float(df_15m["Close"].iloc[-1])
    eval_15m = df_15m
    try:
        last_ts = df_15m.index[-1]
        if isinstance(last_ts, pd.Timestamp):
            ts_utc = last_ts.tz_convert(timezone.utc) if last_ts.tzinfo is not None else last_ts.tz_localize(timezone.utc)
            bar_age = (datetime.now(timezone.utc) - ts_utc.to_pydatetime()).total_seconds()
            if 0.0 <= bar_age < 870.0 and len(df_15m) >= 32:
                eval_15m = df_15m.iloc[:-1]
    except Exception:
        pass

    e15 = enrich_dataframe(eval_15m)
    e1h = enrich_dataframe(df_1h)

    c0 = e15.iloc[-1]
    c1 = e15.iloc[-2]
    c2 = e15.iloc[-3]
    h0 = e1h.iloc[-1]
    h1 = e1h.iloc[-2]

    price = float(c0["Close"])
    if price <= 0 or not np.isfinite(price):
        return []
    if live_price > 0 and np.isfinite(live_price):
        # Abort if live price already drifted violently (> 1.4%) away from the closed signal bar
        if abs(live_price - price) / price > 0.014:
            return []

    atr15 = max(float(c0["atr14"]) if pd.notna(c0["atr14"]) else price * 0.008, price * 0.003)
    atr1h = max(float(h0["atr14"]) if pd.notna(h0["atr14"]) else price * 0.012, price * 0.005)
    vol15 = float(c0["vol_ratio"]) if pd.notna(c0["vol_ratio"]) else 1.0
    rsi15 = float(c0["rsi14"]) if pd.notna(c0["rsi14"]) else 50.0
    rsi1h = float(h0["rsi14"]) if pd.notna(h0["rsi14"]) else 50.0
    adx1h = float(h0["adx14"]) if pd.notna(h0["adx14"]) else 20.0
    h_close = float(h0["Close"])
    h_ema20 = float(h0["ema20"]) if pd.notna(h0["ema20"]) else h_close
    h_ema50 = float(h0["ema50"]) if pd.notna(h0["ema50"]) else h_close
    h1_strong_bear = (h_close < h_ema20 < h_ema50) and (adx1h >= 24.0)
    h1_strong_bull = (h_close > h_ema20 > h_ema50) and (adx1h >= 24.0)

    bb_u15 = float(c0["bb_upper"]) if pd.notna(c0["bb_upper"]) else price * 1.02
    bb_m15 = float(c0["bb_mid"]) if pd.notna(c0["bb_mid"]) else price
    bb_l15 = float(c0["bb_lower"]) if pd.notna(c0["bb_lower"]) else price * 0.98
    bb_w15 = max(bb_u15 - bb_l15, price * 0.004)

    bb_u1h = float(h0["bb_upper"]) if pd.notna(h0["bb_upper"]) else price * 1.03
    bb_m1h = float(h0["bb_mid"]) if pd.notna(h0["bb_mid"]) else price
    bb_l1h = float(h0["bb_lower"]) if pd.notna(h0["bb_lower"]) else price * 0.97
    bb_w1h = max(bb_u1h - bb_l1h, price * 0.006)

    pct_b_15 = (price - bb_l15) / bb_w15
    low_pct_b_15 = (float(c0["Low"]) - bb_l15) / bb_w15
    high_pct_b_15 = (float(c0["High"]) - bb_l15) / bb_w15
    pct_b_1h = (price - bb_l1h) / bb_w1h

    body = abs(float(c0["Close"]) - float(c0["Open"]))
    lower_wick = min(float(c0["Open"]), float(c0["Close"])) - float(c0["Low"])
    upper_wick = float(c0["High"]) - max(float(c0["Open"]), float(c0["Close"]))
    is_green = float(c0["Close"]) >= float(c0["Open"])
    is_red = float(c0["Close"]) < float(c0["Open"])

    signals: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Strategy 1: BOLL Extreme Deviation Reversion (BOLL 深度破轨抄底/摸顶)
    # ------------------------------------------------------------------
    if flags.get("boll_reversion", True):
        # Deep break below lower Bollinger band -> mean reversion LONG
        deep_below_15 = (pct_b_15 <= -0.05) or (low_pct_b_15 <= -0.18 and price <= bb_l15 * 1.003)
        deep_below_1h = pct_b_1h <= -0.04
        stabilizing_long = (lower_wick >= body * 0.8) or is_green or (float(c0["Close"]) > float(c1["Low"]))
        if (deep_below_15 or deep_below_1h) and rsi15 <= 38.0 and stabilizing_long:
            below_pct = max(0.0, (bb_l15 - min(price, float(c0["Low"]))) / price * 100.0)
            swing_low = min(float(c0["Low"]), float(c1["Low"]), float(c2["Low"]))
            risk_d = _clamp_risk_dist(price, max(price - swing_low + 0.35 * atr15, 1.3 * atr15))
            sl = _smart_round(price - risk_d)
            tp1 = _smart_round(max(bb_m15, price + 1.65 * risk_d))
            tp2 = _smart_round(max(bb_m15 + 0.65 * (bb_u15 - bb_m15), price + 3.0 * risk_d))
            score = 78.0 + min(14.0, below_pct * 6.0) + (5.0 if deep_below_1h else 0.0) + (4.0 if lower_wick > body * 1.5 else 0.0)
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "BOLL_EXTREME_REVERSION",
                    "strategy_cn": "BOLL 深度破下轨抄底",
                    "market_regime": "RANGING",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": sl,
                    "take_profit_1": tp1,
                    "take_profit_2": tp2,
                    "confidence": int(min(94, round(score))),
                    "tag": f"BOLL破下轨(-{below_pct:.2f}%)",
                    "reason": f"K线深度跌破 BOLL 下轨({bb_l15:g}，偏离-{below_pct:.2f}%，%B={pct_b_15:.2f})且 RSI={rsi15:.0f} 超卖企稳，看反弹回归中轨 {bb_m15:g}",
                }
            )

        # Deep break above upper Bollinger band -> mean reversion SHORT
        deep_above_15 = (pct_b_15 >= 1.05) or (high_pct_b_15 >= 1.18 and price >= bb_u15 * 0.997)
        deep_above_1h = pct_b_1h >= 1.04
        stabilizing_short = (upper_wick >= body * 0.8) or is_red or (float(c0["Close"]) < float(c1["High"]))
        if (deep_above_15 or deep_above_1h) and rsi15 >= 62.0 and stabilizing_short:
            above_pct = max(0.0, (max(price, float(c0["High"])) - bb_u15) / price * 100.0)
            swing_high = max(float(c0["High"]), float(c1["High"]), float(c2["High"]))
            risk_d = _clamp_risk_dist(price, max(swing_high - price + 0.35 * atr15, 1.3 * atr15))
            sl = _smart_round(price + risk_d)
            tp1 = _smart_round(min(bb_m15, price - 1.65 * risk_d))
            tp2 = _smart_round(min(bb_m15 - 0.65 * (bb_m15 - bb_l15), price - 3.0 * risk_d))
            score = 78.0 + min(14.0, above_pct * 6.0) + (5.0 if deep_above_1h else 0.0) + (4.0 if upper_wick > body * 1.5 else 0.0)
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "BOLL_EXTREME_REVERSION",
                    "strategy_cn": "BOLL 深度破上轨摸顶",
                    "market_regime": "RANGING",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": sl,
                    "take_profit_1": tp1,
                    "take_profit_2": tp2,
                    "confidence": int(min(94, round(score))),
                    "tag": f"BOLL破上轨(+{above_pct:.2f}%)",
                    "reason": f"K线大幅冲破 BOLL 上轨({bb_u15:g}，偏离+{above_pct:.2f}%，%B={pct_b_15:.2f})且 RSI={rsi15:.0f} 超买滞涨，看回落回归中轨 {bb_m15:g}",
                }
            )

    # ------------------------------------------------------------------
    # Strategy 2: MACD Golden / Death Cross Near Zero Line (MACD 0轴附近金叉/死叉)
    # ------------------------------------------------------------------
    if flags.get("macd_zero_cross", True):
        for tf_name, cur_bar, prev_bar, prev2_bar, tf_atr in (
            ("15m", c0, c1, c2, atr15),
            ("1H", h0, h1, e1h.iloc[-3], atr1h),
        ):
            m0, s0, hist0 = float(cur_bar["macd"]), float(cur_bar["macd_signal"]), float(cur_bar["macd_hist"])
            m1, s1 = float(prev_bar["macd"]), float(prev_bar["macd_signal"])
            m2, s2 = float(prev2_bar["macd"]), float(prev2_bar["macd_signal"])
            near_zero = abs(m0) <= max(tf_atr * 0.70, price * 0.0045)
            tf_vol = float(cur_bar["vol_ratio"]) if pd.notna(cur_bar["vol_ratio"]) else 1.0
            tf_ema20 = float(cur_bar["ema20"]) if pd.notna(cur_bar["ema20"]) else price

            golden = ((m1 <= s1 and m0 > s0) or (m2 <= s2 and m1 > s1 and hist0 > float(prev_bar["macd_hist"]))) and hist0 > 0
            death = ((m1 >= s1 and m0 < s0) or (m2 >= s2 and m1 < s1 and hist0 < float(prev_bar["macd_hist"]))) and hist0 < 0

            if golden and near_zero and price >= tf_ema20 * 0.995 and rsi15 < 70:
                risk_d = _clamp_risk_dist(price, 1.55 * atr15)
                score = 80.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, max(0.0, (tf_vol - 1.0) * 8.0))
                signals.append(
                    {
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_CROSS",
                        "strategy_cn": f"MACD {tf_name} 零轴金叉",
                        "market_regime": "TRENDING_UP",
                        "action": "OPEN_LONG",
                        "side": "LONG",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price - risk_d),
                        "take_profit_1": _smart_round(price + 1.75 * risk_d),
                        "take_profit_2": _smart_round(price + 3.3 * risk_d),
                        "confidence": int(min(93, round(score))),
                        "tag": f"MACD-{tf_name}零轴金叉",
                        "reason": f"{tf_name} MACD 在 0 轴附近形成金叉(DIF={m0:.5g} 上穿 DEA={s0:.5g})，红柱转正且量比 {tf_vol:.1f}x，顺势启动建多",
                    }
                )
                break
            if death and near_zero and price <= tf_ema20 * 1.005 and rsi15 > 30:
                risk_d = _clamp_risk_dist(price, 1.55 * atr15)
                score = 80.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, max(0.0, (tf_vol - 1.0) * 8.0))
                signals.append(
                    {
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_CROSS",
                        "strategy_cn": f"MACD {tf_name} 零轴死叉",
                        "market_regime": "TRENDING_DOWN",
                        "action": "OPEN_SHORT",
                        "side": "SHORT",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price + risk_d),
                        "take_profit_1": _smart_round(price - 1.75 * risk_d),
                        "take_profit_2": _smart_round(price - 3.3 * risk_d),
                        "confidence": int(min(93, round(score))),
                        "tag": f"MACD-{tf_name}零轴死叉",
                        "reason": f"{tf_name} MACD 在 0 轴附近形成死叉(DIF={m0:.5g} 下穿 DEA={s0:.5g})，绿柱转负且量比 {tf_vol:.1f}x，顺势破位建空",
                    }
                )
                break

    # ------------------------------------------------------------------
    # Strategy 3: MACD Zero-Line Breakout / Breakdown (MACD 突破/跌破 0 轴)
    # ------------------------------------------------------------------
    if flags.get("macd_zero_breakout", True):
        for tf_name, cur_bar, prev_bar, prev2_bar in (
            ("15m", c0, c1, c2),
            ("1H", h0, h1, e1h.iloc[-3]),
        ):
            m0, hist0 = float(cur_bar["macd"]), float(cur_bar["macd_hist"])
            m1, m2 = float(prev_bar["macd"]), float(prev2_bar["macd"])
            tf_vol = float(cur_bar["vol_ratio"]) if pd.notna(cur_bar["vol_ratio"]) else 1.0
            tf_ema20 = float(cur_bar["ema20"]) if pd.notna(cur_bar["ema20"]) else price

            break_up = ((m1 <= 0.0 and m0 > 0.0) or (m2 <= 0.0 and m1 > 0.0 and m0 > m1)) and hist0 > 0
            break_dn = ((m1 >= 0.0 and m0 < 0.0) or (m2 >= 0.0 and m1 < 0.0 and m0 < m1)) and hist0 < 0

            if break_up and price > tf_ema20 and tf_vol >= 1.15 and rsi15 < 72:
                risk_d = _clamp_risk_dist(price, 1.65 * atr15)
                score = 81.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, (tf_vol - 1.0) * 7.0)
                signals.append(
                    {
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_BREAKOUT",
                        "strategy_cn": f"MACD {tf_name} 突破0轴",
                        "market_regime": "TRENDING_UP",
                        "action": "OPEN_LONG",
                        "side": "LONG",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price - risk_d),
                        "take_profit_1": _smart_round(price + 1.8 * risk_d),
                        "take_profit_2": _smart_round(price + 3.5 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"MACD-{tf_name}上穿0轴",
                        "reason": f"{tf_name} MACD 强势突破 0 轴进入多头水域(DIF={m0:+.5g})，站稳 EMA20 且放量 {tf_vol:.1f}x，趋势确立建多",
                    }
                )
                break
            if break_dn and price < tf_ema20 and tf_vol >= 1.15 and rsi15 > 28:
                risk_d = _clamp_risk_dist(price, 1.65 * atr15)
                score = 81.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, (tf_vol - 1.0) * 7.0)
                signals.append(
                    {
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_BREAKOUT",
                        "strategy_cn": f"MACD {tf_name} 跌破0轴",
                        "market_regime": "TRENDING_DOWN",
                        "action": "OPEN_SHORT",
                        "side": "SHORT",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price + risk_d),
                        "take_profit_1": _smart_round(price - 1.8 * risk_d),
                        "take_profit_2": _smart_round(price - 3.5 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"MACD-{tf_name}下穿0轴",
                        "reason": f"{tf_name} MACD 放量跌破 0 轴转入空头水域(DIF={m0:+.5g})，失守 EMA20 且放量 {tf_vol:.1f}x，趋势确立建空",
                    }
                )
                break

    # ------------------------------------------------------------------
    # Strategy 4: RSI Extreme + High-Volume Wick / Engulfing Reversal
    # ------------------------------------------------------------------
    if flags.get("rsi_wick_reversal", True):
        prev_red = float(c1["Close"]) < float(c1["Open"])
        prev_green = float(c1["Close"]) > float(c1["Open"])
        bull_engulf = prev_red and is_green and float(c0["Close"]) > float(c1["Open"])
        bear_engulf = prev_green and is_red and float(c0["Close"]) < float(c1["Open"])
        bull_pin = lower_wick > max(body, price * 0.001) * 1.8 and upper_wick < lower_wick * 0.45
        bear_pin = upper_wick > max(body, price * 0.001) * 1.8 and lower_wick < upper_wick * 0.45

        if (rsi15 <= 32.0 or rsi1h <= 33.0) and vol15 >= 1.45 and (bull_pin or bull_engulf):
            risk_d = _clamp_risk_dist(price, max(price - float(c0["Low"]) + 0.3 * atr15, 1.3 * atr15))
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI超卖放量针反转",
                    "market_regime": "RANGING",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price - risk_d),
                    "take_profit_1": _smart_round(price + 1.7 * risk_d),
                    "take_profit_2": _smart_round(price + 3.2 * risk_d),
                    "confidence": int(min(92, round(79.0 + min(10.0, (vol15 - 1.2) * 8.0)))),
                    "tag": f"RSI超卖({rsi15:.0f})+放量反转",
                    "reason": f"RSI={rsi15:.0f} 超卖区出现{'长下影探底针' if bull_pin else '放量阳包阴'}（量比 {vol15:.1f}x），抄底反抽建多",
                }
            )
        elif (rsi15 >= 68.0 or rsi1h >= 67.0) and vol15 >= 1.45 and (bear_pin or bear_engulf):
            risk_d = _clamp_risk_dist(price, max(float(c0["High"]) - price + 0.3 * atr15, 1.3 * atr15))
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI超买放量针反转",
                    "market_regime": "RANGING",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price + risk_d),
                    "take_profit_1": _smart_round(price - 1.7 * risk_d),
                    "take_profit_2": _smart_round(price - 3.2 * risk_d),
                    "confidence": int(min(92, round(79.0 + min(10.0, (vol15 - 1.2) * 8.0)))),
                    "tag": f"RSI超买({rsi15:.0f})+放量反转",
                    "reason": f"RSI={rsi15:.0f} 超买区出现{'长上影滞涨针' if bear_pin else '放量阴包阳'}（量比 {vol15:.1f}x），高空回调建空",
                }
            )

    # ------------------------------------------------------------------
    # Strategy 5: SuperTrend Flip + KDJ Extreme + VWAP/Taker Buy Resonance
    # ------------------------------------------------------------------
    if flags.get("supertrend_kdj", True):
        st_dir0, st_dir1 = int(c0["supertrend_dir"]), int(c1["supertrend_dir"])
        k0, d0, j0 = float(c0["kdj_k"]), float(c0["kdj_d"]), float(c0["kdj_j"])
        k1, d1 = float(c1["kdj_k"]), float(c1["kdj_d"])
        vwap15 = float(c0["vwap"])
        taker3 = float(e15["taker_buy_pct"].tail(3).mean())

        st_flip_bull = st_dir1 == -1 and st_dir0 == 1
        st_flip_bear = st_dir1 == 1 and st_dir0 == -1
        kdj_low_gold = (k1 <= d1 and k0 > d0) and (min(j0, float(c1["kdj_j"])) <= 12.0) and price >= vwap15 * 0.985
        kdj_high_dead = (k1 >= d1 and k0 < d0) and (max(j0, float(c1["kdj_j"])) >= 88.0) and price <= vwap15 * 1.015

        if (st_flip_bull and vol15 >= 1.15) or (kdj_low_gold and taker3 >= 52.0):
            risk_d = _clamp_risk_dist(price, 1.55 * atr15)
            lbl = "SuperTrend翻多" if st_flip_bull else f"KDJ低位金叉(J={j0:.0f})"
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "SUPERTREND_KDJ",
                    "strategy_cn": lbl,
                    "market_regime": "TRENDING_UP" if st_flip_bull else "RANGING",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price - risk_d),
                    "take_profit_1": _smart_round(price + 1.8 * risk_d),
                    "take_profit_2": _smart_round(price + 3.4 * risk_d),
                    "confidence": int(min(94, round(81.0 + (4.0 if taker3 >= 55.0 else 0.0) + (3.0 if price >= vwap15 else 0.0)))),
                    "tag": lbl,
                    "reason": f"15m 触发 {lbl}，主力成本线 VWAP={vwap15:g}，近3根主动买盘占比 {taker3:.1f}%，顺势建多",
                }
            )
        elif (st_flip_bear and vol15 >= 1.15) or (kdj_high_dead and taker3 <= 48.0):
            risk_d = _clamp_risk_dist(price, 1.55 * atr15)
            lbl = "SuperTrend翻空" if st_flip_bear else f"KDJ高位死叉(J={j0:.0f})"
            signals.append(
                {
                    "symbol": symbol,
                    "strategy": "SUPERTREND_KDJ",
                    "strategy_cn": lbl,
                    "market_regime": "TRENDING_DOWN" if st_flip_bear else "RANGING",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price + risk_d),
                    "take_profit_1": _smart_round(price - 1.8 * risk_d),
                    "take_profit_2": _smart_round(price - 3.4 * risk_d),
                    "confidence": int(min(94, round(81.0 + (4.0 if taker3 <= 45.0 else 0.0) + (3.0 if price <= vwap15 else 0.0)))),
                    "tag": lbl,
                    "reason": f"15m 触发 {lbl}，主力成本线 VWAP={vwap15:g}，近3根主动买盘仅 {taker3:.1f}%（主动卖盘主导），顺势建空",
                }
            )

    # High-Win-Rate Precision Filters:
    # 1) Block signals fighting strong 1H waterfall bear / vertical bull trends (anti-falling-knife)
    # 2) Block signals fighting real Binance 3-bar Taker Buy Ratio (CVD) order flow
    taker3_all = float(e15["taker_buy_pct"].tail(3).mean())
    has_real_taker = "taker_buy_base" in eval_15m.columns
    vwap_all = float(c0["vwap"])
    filtered: list[dict[str, Any]] = []
    for sig in signals:
        if sig["side"] == "LONG":
            if h1_strong_bear:
                continue  # Never catch a falling knife during a strong 1H bear trend (ADX >= 24)
            if has_real_taker and taker3_all < 47.0:
                continue  # Never buy while active market sellers still dominate > 53% of volume
            if taker3_all >= 56.0:
                sig["confidence"] = min(96, sig["confidence"] + 4)
                sig["reason"] += f"；主动买盘强势({taker3_all:.0f}%)"
        else:
            if h1_strong_bull:
                continue  # Never short into a strong 1H bull squeeze (ADX >= 24)
            if has_real_taker and taker3_all > 53.0:
                continue  # Never short while active market buyers still dominate > 53% of volume
            if taker3_all <= 44.0:
                sig["confidence"] = min(96, sig["confidence"] + 4)
                sig["reason"] += f"；主动卖盘主导(买盘仅{taker3_all:.0f}%)"
        sig["vwap"] = _smart_round(vwap_all)
        sig["taker_buy_pct"] = round(taker3_all, 1)
        filtered.append(sig)

    filtered.sort(key=lambda s: s["confidence"], reverse=True)
    return filtered


def summarize_symbol_confluence(signals: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate multiple triggered strategies on the same symbol into a single confluence-scored signal.

    Returns None when signals are empty or LONG/SHORT directions are equally deadlocked (conflicting).
    """
    if not signals:
        return None

    longs = [s for s in signals if s.get("side") == "LONG"]
    shorts = [s for s in signals if s.get("side") == "SHORT"]
    long_cnt = len({s["strategy"] for s in longs})
    short_cnt = len({s["strategy"] for s in shorts})

    # If LONG and SHORT tie in strategy count on the same candle, skip ambiguous whipsaw candle
    if long_cnt > 0 and short_cnt > 0 and long_cnt == short_cnt:
        return None

    chosen_list = longs if long_cnt > short_cnt else shorts
    chosen_list = sorted(chosen_list, key=lambda s: s["confidence"], reverse=True)
    primary = dict(chosen_list[0])

    # Preserve unique strategy names in priority order
    seen: set[str] = set()
    unique_sigs: list[dict[str, Any]] = []
    for s in chosen_list:
        if s["strategy"] not in seen:
            seen.add(s["strategy"])
            unique_sigs.append(s)

    confluence_count = len(unique_sigs)
    cn_names = [s["strategy_cn"] for s in unique_sigs]
    primary["confluence_count"] = confluence_count
    primary["confluence_strategies"] = cn_names
    primary["confluence_badge"] = f"{confluence_count}战法共振" if confluence_count >= 2 else "单战法触发"

    if confluence_count >= 2:
        primary["confidence"] = min(97, int(primary["confidence"]) + 5 * (confluence_count - 1))
        primary["strategy_cn"] = f"{confluence_count}战法共振({'+'.join(cn_names[:2])})"
        primary["tag"] = f"★{confluence_count}战法共振:" + "+".join(s["tag"] for s in unique_sigs[:2])
        extra_reasons = "；".join(s["reason"] for s in unique_sigs[1:3])
        primary["reason"] = f"【{confluence_count}大战法同向共振】{primary['reason']}；同步共振：{extra_reasons}"

    return primary


def evaluate_binance_coin_intelligence(
    signal: dict[str, Any],
    radar_item: dict[str, Any],
    derivatives: dict[str, Any],
) -> tuple[bool, float, str]:
    """Validate an indicator signal against live Binance USD-M Futures liquidity, funding rate, OI & L/S crowding."""
    side = signal["side"]
    strat = signal["strategy"]
    score = float(signal.get("confidence", 78))
    notes: list[str] = []

    qvol = float(radar_item.get("quote_volume_24h") or 0.0)
    if qvol > 0 and qvol < 15_000_000:
        return False, 0.0, f"币安 24H 合约成交额过低 (${qvol / 1e6:.1f}M < $15M)，防滑点跳过"
    if qvol >= 100_000_000:
        score += 3.0
        notes.append(f"24H成交额${qvol / 1e6:.0f}M充裕")

    fr = derivatives.get("funding_rate_pct")
    if fr is not None:
        fr_val = float(fr)
        if side == "LONG" and fr_val >= 0.06:
            return False, 0.0, f"币安正费率过高({fr_val:+.4f}%)多头极度拥挤，过滤防洗多"
        if side == "SHORT" and fr_val <= -0.06:
            return False, 0.0, f"币安负费率过深({fr_val:+.4f}%)空头极度拥挤，过滤防轧空"
        if side == "LONG" and fr_val < 0:
            score += 4.0
            notes.append(f"负费率({fr_val:+.4f}%)具轧空优势")
        elif side == "SHORT" and fr_val > 0.02:
            score += 3.0
            notes.append(f"正费率({fr_val:+.4f}%)利好高空")
        else:
            notes.append(f"费率{fr_val:+.4f}%健康")

    oi_chg = derivatives.get("oi_change_4h_pct")
    if oi_chg is not None:
        oi_val = float(oi_chg)
        if strat in ("MACD_ZERO_CROSS", "MACD_ZERO_BREAKOUT"):
            if oi_val >= 1.5:
                score += 4.0
                notes.append(f"4H OI增{oi_val:+.1f}%真资金进场")
            elif oi_val <= -5.0:
                score -= 5.0
                notes.append(f"OI流出{oi_val:+.1f}%")

    ls = derivatives.get("top_long_short_ratio")
    if ls is not None:
        ls_val = float(ls)
        if side == "LONG" and ls_val >= 2.8:
            score -= 6.0
            notes.append(f"大户多空比偏高({ls_val:.2f})")
        elif side == "SHORT" and ls_val <= 0.45:
            score -= 6.0
            notes.append(f"大户多空比偏低({ls_val:.2f})")
        else:
            notes.append(f"大户多空比{ls_val:.2f}")

    circ = float(radar_item.get("circulating_ratio") or 1.0)
    if circ < 0.25 and side == "LONG":
        score -= 4.0
        notes.append(f"低流通率{circ * 100:.0f}%")

    final_score = round(min(98.0, score), 1)
    passed = final_score >= 81.0
    summary = " · ".join(notes) if notes else "币安资金面校验通过"
    return passed, final_score, summary
