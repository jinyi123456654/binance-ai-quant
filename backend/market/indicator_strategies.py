"""Precision quantitative indicator strategies (5-state Regime Router + 7 symmetric causal strategies)
combined with Binance USD-M Futures derivatives intelligence (24h volume, funding squeeze, Price x OI 4-quadrant, CVD, L/S crowding)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from backend.market.binance_data import drop_unclosed_bar, worst_data_source
from backend.market.indicators import _smart_round, classify_market_regime, enrich_dataframe


def _clamp_risk_dist(price: float, raw_dist: float, min_pct: float = 0.010, max_pct: float = 0.032) -> float:
    lo = price * min_pct
    hi = price * max_pct
    return float(min(max(raw_dist, lo), hi))


def _compute_4h_macro_bias(df_4h: pd.DataFrame | None) -> str:
    """Evaluate 4H macro bias: STRONG_BULL | BULL | NEUTRAL | BEAR | STRONG_BEAR."""
    if df_4h is None or len(df_4h) < 30:
        return "NEUTRAL"
    e4 = enrich_dataframe(df_4h)
    f0 = e4.iloc[-1]
    c = float(f0["Close"])
    e20 = float(f0["ema20"]) if pd.notna(f0["ema20"]) else c
    e50 = float(f0["ema50"]) if pd.notna(f0["ema50"]) else c
    adx = float(f0["adx14"]) if pd.notna(f0["adx14"]) else 20.0
    pdi = float(f0["plus_di"]) if pd.notna(f0["plus_di"]) else 20.0
    mdi = float(f0["minus_di"]) if pd.notna(f0["minus_di"]) else 20.0
    mhist = float(f0["macd_hist"]) if pd.notna(f0["macd_hist"]) else 0.0

    if c < e20 < e50 and adx >= 25.0 and mdi > pdi:
        return "STRONG_BEAR"
    if c > e20 > e50 and adx >= 25.0 and pdi > mdi:
        return "STRONG_BULL"
    if c < e50 and mhist <= 0.0:
        return "BEAR"
    if c > e50 and mhist >= 0.0:
        return "BULL"
    return "NEUTRAL"


def _count_pullbacks_since_cross(e15: pd.DataFrame, side: str) -> int:
    """Count distinct EMA20/ZLEMA21 pullback episodes since the most recent EMA20/50 or ZLEMA21/55 cross."""
    sub = e15.tail(60)
    n = len(sub)
    if n < 10:
        return 0
    e20 = sub["ema20"].to_numpy(dtype=float)
    e50 = sub["ema50"].to_numpy(dtype=float)
    z21 = sub["zlema21"].to_numpy(dtype=float)
    z55 = sub["zlema55"].to_numpy(dtype=float)
    highs = sub["High"].to_numpy(dtype=float)
    lows = sub["Low"].to_numpy(dtype=float)
    closes = sub["Close"].to_numpy(dtype=float)

    start = 0
    found_ema_cross = False
    if side == "LONG":
        for i in range(n - 1, 0, -1):
            if e20[i] > e50[i] and e20[i - 1] <= e50[i - 1]:
                start = i
                found_ema_cross = True
                break
        if not found_ema_cross:
            for i in range(n - 1, 0, -1):
                if z21[i] > z55[i] and z21[i - 1] <= z55[i - 1]:
                    start = i
                    break
    else:
        for i in range(n - 1, 0, -1):
            if e20[i] < e50[i] and e20[i - 1] >= e50[i - 1]:
                start = i
                found_ema_cross = True
                break
        if not found_ema_cross:
            for i in range(n - 1, 0, -1):
                if z21[i] < z55[i] and z21[i - 1] >= z55[i - 1]:
                    start = i
                    break

    count = 0
    in_pullback = False
    seen_impulse = (closes[start] > e20[start] * 1.002) if side == "LONG" else (closes[start] < e20[start] * 0.998)
    for i in range(start, n):
        if side == "LONG":
            if seen_impulse and lows[i] <= e20[i] * 1.003:
                if not in_pullback:
                    count += 1
                    in_pullback = True
            elif closes[i] > e20[i] * 1.005 and lows[i] > e20[i] * 1.004:
                seen_impulse = True
                in_pullback = False
        else:
            if seen_impulse and highs[i] >= e20[i] * 0.997:
                if not in_pullback:
                    count += 1
                    in_pullback = True
            elif closes[i] < e20[i] * 0.995 and highs[i] < e20[i] * 0.996:
                seen_impulse = True
                in_pullback = False
    return count


def detect_indicator_signals(
    symbol: str,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame | None = None,
    enabled: dict[str, bool] | None = None,
    require_real_taker: bool = True,
    enforce_freshness: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate regime-gated indicator strategies strictly on confirmed closed 15m + 1H + 4H OHLCV.

    Fail-closed data gate (defaults): freshness is enforced and 4H data is
    mandatory — missing/short 4H or stale bars on any timeframe yield no new
    entry signals. Historical backtests must pass enforce_freshness=False
    explicitly (and still supply real 4H bars).
    """
    if df_15m is None or len(df_15m) < 30 or df_1h is None or len(df_1h) < 30:
        return []
    # 4H macro context is mandatory: no 4H data -> no new entry signals
    # (never degrade to a NEUTRAL bias pass-through).
    if df_4h is None or len(df_4h) < 30:
        return []

    flags: dict[str, bool] = {
        "boll_reversion": True,
        "macd_zero_cross": True,
        "macd_zero_breakout": True,
        "rsi_wick_reversal": True,
        "supertrend_kdj": True,
        "squeeze_breakout": True,
        "holy_grail_pullback": True,
        "sfp_sweep": True,
        "regime_filter_enabled": True,
    }
    if enabled:
        flags.update({k: bool(v) for k, v in enabled.items()})

    # Anti-fakeout Closed-Candle Guard across ALL timeframes (15m, 1H, 4H)
    live_price = float(df_15m["Close"].iloc[-1])
    eval_15m = drop_unclosed_bar(df_15m, "15m") if len(df_15m) >= 32 else df_15m
    eval_1h = drop_unclosed_bar(df_1h, "1h") if len(df_1h) >= 32 else df_1h
    eval_4h = drop_unclosed_bar(df_4h, "4h") if len(df_4h) >= 32 else df_4h
    if eval_4h is None or len(eval_4h) < 30:
        return []

    if enforce_freshness:
        # Max age of the last closed bar's open time per timeframe
        # (15m: 40m, 1H: 2h15m, 4H: 9h). Stale or future-dated bars on ANY
        # timeframe block new entry signals.
        _max_age_sec = {"15m": 2400.0, "1h": 8100.0, "4h": 32400.0}
        try:
            now_utc = datetime.now(timezone.utc)
            for _df, _tf in ((eval_15m, "15m"), (eval_1h, "1h"), (eval_4h, "4h")):
                last_ts = _df.index[-1]
                if not isinstance(last_ts, pd.Timestamp):
                    return []
                ts_utc = last_ts.tz_convert(timezone.utc) if last_ts.tzinfo is not None else last_ts.tz_localize(timezone.utc)
                age_sec = (now_utc - ts_utc.to_pydatetime()).total_seconds()
                if age_sec > _max_age_sec[_tf] or age_sec < -300.0:
                    return []
        except Exception:
            return []

    e15 = enrich_dataframe(eval_15m)
    e1h = enrich_dataframe(eval_1h)

    c0 = e15.iloc[-1]
    c1 = e15.iloc[-2]
    c2 = e15.iloc[-3]
    c3 = e15.iloc[-4] if len(e15) >= 4 else c2
    h0 = e1h.iloc[-1]
    h1 = e1h.iloc[-2]

    # Fail-closed warmup guard: never fabricate 50.0 when core indicators are NaN
    if any(pd.isna(c0[k]) for k in ("rsi14", "atr14", "ema20", "adx14")) or any(
        pd.isna(h0[k]) for k in ("rsi14", "atr14", "ema20", "adx14")
    ):
        return []

    price = float(c0["Close"])
    if price <= 0 or not np.isfinite(price):
        return []
    if live_price > 0 and np.isfinite(live_price):
        if abs(live_price - price) / price > 0.014:
            return []

    regime_filter_on = flags.get("regime_filter_enabled", True)
    regime = classify_market_regime(e1h, e15)
    if regime_filter_on and regime == "HIGH_VOL_CHAOS":
        return []
    eff_regime = regime if regime_filter_on else "UNFILTERED"
    bias_4h = _compute_4h_macro_bias(eval_4h)

    atr15 = max(float(c0["atr14"]) if pd.notna(c0["atr14"]) else price * 0.008, price * 0.003)
    atr1h = max(float(h0["atr14"]) if pd.notna(h0["atr14"]) else price * 0.012, price * 0.005)
    vol15 = float(c0["vol_ratio"]) if pd.notna(c0["vol_ratio"]) else 1.0
    vol1h = float(h0["vol_ratio"]) if pd.notna(h0["vol_ratio"]) else 1.0
    rsi15 = float(c0["rsi14"]) if pd.notna(c0["rsi14"]) else 50.0
    rsi1h = float(h0["rsi14"]) if pd.notna(h0["rsi14"]) else 50.0
    rsi2_0 = float(c0["rsi2"]) if pd.notna(c0["rsi2"]) else 50.0
    rsi2_1 = float(c1["rsi2"]) if pd.notna(c1["rsi2"]) else 50.0
    adx15 = float(c0["adx14"]) if pd.notna(c0["adx14"]) else 20.0
    adx1h = float(h0["adx14"]) if pd.notna(h0["adx14"]) else 20.0
    ker15 = float(c0["ker14"]) if pd.notna(c0["ker14"]) else 0.25
    ker1h = float(h0["ker14"]) if pd.notna(h0["ker14"]) else 0.25
    chop15 = float(c0["chop14"]) if pd.notna(c0["chop14"]) else 50.0
    chop1h = float(h0["chop14"]) if pd.notna(h0["chop14"]) else 50.0

    h_close = float(h0["Close"])
    h_ema20 = float(h0["ema20"]) if pd.notna(h0["ema20"]) else h_close
    h_ema50 = float(h0["ema50"]) if pd.notna(h0["ema50"]) else h_close
    h_ema200 = float(h0["ema200"]) if pd.notna(h0["ema200"]) else h_close
    h1_strong_bear = (h_close < h_ema20 < h_ema50) and (adx1h >= 24.0)
    h1_strong_bull = (h_close > h_ema20 > h_ema50) and (adx1h >= 24.0)

    bb_u15 = float(c0["bb_upper"]) if pd.notna(c0["bb_upper"]) else price * 1.02
    bb_m15 = float(c0["bb_mid"]) if pd.notna(c0["bb_mid"]) else price
    bb_l15 = float(c0["bb_lower"]) if pd.notna(c0["bb_lower"]) else price * 0.98
    bb_w15 = max(bb_u15 - bb_l15, price * 0.004)

    bb_u1h = float(h0["bb_upper"]) if pd.notna(h0["bb_upper"]) else price * 1.03
    bb_l1h = float(h0["bb_lower"]) if pd.notna(h0["bb_lower"]) else price * 0.97
    bb_w1h = max(bb_u1h - bb_l1h, price * 0.006)

    pct_b_15 = (price - bb_l15) / bb_w15
    low_pct_b_15 = (float(c0["Low"]) - bb_l15) / bb_w15
    high_pct_b_15 = (float(c0["High"]) - bb_l15) / bb_w15
    pct_b_1h = (price - bb_l1h) / bb_w1h

    sqz_rel_15 = bool(c0["squeeze_release"]) if pd.notna(c0["squeeze_release"]) else False
    sqz_rel_1h = bool(h0["squeeze_release"]) if pd.notna(h0["squeeze_release"]) else False
    sqz_mom_0 = float(c0["sqz_mom"]) if pd.notna(c0["sqz_mom"]) else 0.0
    sqz_mom_1 = float(c1["sqz_mom"]) if pd.notna(c1["sqz_mom"]) else 0.0

    body = abs(float(c0["Close"]) - float(c0["Open"]))
    candle_rng = max(float(c0["High"]) - float(c0["Low"]), 1e-9)
    lower_wick = min(float(c0["Open"]), float(c0["Close"])) - float(c0["Low"])
    upper_wick = float(c0["High"]) - max(float(c0["Open"]), float(c0["Close"]))
    is_green = float(c0["Close"]) >= float(c0["Open"])
    is_red = float(c0["Close"]) < float(c0["Open"])

    has_real_taker = "taker_buy_base" in eval_15m.columns and bool(eval_15m["taker_buy_base"].tail(3).notna().all())
    if require_real_taker and not has_real_taker:
        return []
    # Signal source = worst across 15m/1H/4H (missing label = unavailable).
    # Always explicit so downstream risk gates never see None/unknown.
    data_source = worst_data_source(
        df_15m.attrs.get("data_source"),
        df_1h.attrs.get("data_source"),
        df_4h.attrs.get("data_source"),
    )
    taker2 = float(e15["taker_buy_pct"].tail(2).mean())
    taker3 = float(e15["taker_buy_pct"].tail(3).mean())
    taker_1h = float(e1h["taker_buy_pct"].tail(3).mean())
    cvd_div_15 = str(c0["cvd_div"]) if pd.notna(c0["cvd_div"]) else "NONE"
    sfp_sig_15 = str(c0["sfp_signal"]) if pd.notna(c0["sfp_signal"]) else "NONE"
    fi2_0 = float(c0["force_index_2"]) if pd.notna(c0["force_index_2"]) else 0.0
    fi2_1 = float(c1["force_index_2"]) if pd.notna(c1["force_index_2"]) else 0.0
    fi2_2 = float(c2["force_index_2"]) if pd.notna(c2["force_index_2"]) else 0.0

    signals: list[dict[str, Any]] = []

    def _base_meta() -> dict[str, Any]:
        return {
            "detected_regime": regime,
            "ker14": round(ker1h, 3),
            "chop14": round(chop1h, 1),
            "cvd_div": cvd_div_15,
            "sfp_signal": sfp_sig_15,
            "bias_4h": bias_4h,
            "data_source": data_source,
            "has_real_taker": has_real_taker,
        }

    # ------------------------------------------------------------------
    # Strategy 1: BOLL Extreme Reversion (Regime-Gated vs BandWalk / Squeeze Release)
    # ------------------------------------------------------------------
    if flags.get("boll_reversion", True):
        boll_long_regime_ok = eff_regime in ("RANGING", "UNFILTERED")
        boll_short_regime_ok = eff_regime in ("RANGING", "UNFILTERED")

        bandwalk_down = (
            is_red
            and float(c0["Close"]) < bb_l15
            and pd.notna(c1["bb_lower"])
            and float(c1["Close"]) < float(c1["bb_lower"])
            and lower_wick < body * 0.5
        )
        bandwalk_up = (
            is_green
            and float(c0["Close"]) > bb_u15
            and pd.notna(c1["bb_upper"])
            and float(c1["Close"]) > float(c1["bb_upper"])
            and upper_wick < body * 0.5
        )
        sqz_break_dn = (sqz_rel_1h and pct_b_1h < -0.10 and vol1h >= 1.8) or (
            sqz_rel_15 and sqz_mom_0 < 0 and is_red and has_real_taker and taker3 < 48.0
        )
        sqz_break_up = (sqz_rel_1h and pct_b_1h > 1.10 and vol1h >= 1.8) or (
            sqz_rel_15 and sqz_mom_0 > 0 and is_green and has_real_taker and taker3 > 52.0
        )

        deep_below_15 = (pct_b_15 <= -0.05) or (low_pct_b_15 <= -0.18 and price <= bb_l15 * 1.003)
        deep_below_1h = pct_b_1h <= -0.04
        stabilizing_long = (lower_wick >= body * 0.8) or is_green or (float(c0["Close"]) > float(c1["Low"]))
        kdj_j0 = float(c0["kdj_j"]) if pd.notna(c0["kdj_j"]) else 50.0
        taker_ok_long = (not has_real_taker) or (taker2 >= 48.0) or (cvd_div_15 == "BULL")

        if (
            boll_long_regime_ok
            and not bandwalk_down
            and not sqz_break_dn
            and (deep_below_15 or deep_below_1h)
            and rsi15 <= 38.0
            and kdj_j0 <= 25.0
            and stabilizing_long
            and taker_ok_long
        ):
            below_pct = max(0.0, (bb_l15 - min(price, float(c0["Low"]))) / price * 100.0)
            swing_low = min(float(c0["Low"]), float(c1["Low"]), float(c2["Low"]))
            risk_d = _clamp_risk_dist(price, max(price - swing_low + 0.35 * atr15, 1.3 * atr15))
            sl = _smart_round(price - risk_d)
            tp1 = _smart_round(max(bb_m15, price + 2.0 * risk_d))
            tp2 = _smart_round(max(bb_u15, price + 3.8 * risk_d))
            score = 78.0 + min(14.0, below_pct * 6.0) + (5.0 if deep_below_1h else 0.0) + (4.0 if lower_wick > body * 1.5 else 0.0)
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "BOLL_EXTREME_REVERSION",
                    "strategy_cn": "BOLL 深度破下轨抄底",
                    "market_regime": regime if regime_filter_on else "RANGING",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": sl,
                    "take_profit_1": tp1,
                    "take_profit_2": tp2,
                    "confidence": int(min(94, round(score))),
                    "tag": f"BOLL破下轨(-{below_pct:.2f}%)",
                    "reason": f"Regime={regime} 下K线深度跌破 BOLL 下轨({bb_l15:g}，偏离-{below_pct:.2f}%，%B={pct_b_15:.2f})且 RSI={rsi15:.0f}/J={kdj_j0:.0f} 超卖企稳，看反弹回归中轨 {bb_m15:g}",
                }
            )

        deep_above_15 = (pct_b_15 >= 1.05) or (high_pct_b_15 >= 1.18 and price >= bb_u15 * 0.997)
        deep_above_1h = pct_b_1h >= 1.04
        stabilizing_short = (upper_wick >= body * 0.8) or is_red or (float(c0["Close"]) < float(c1["High"]))
        taker_ok_short = (not has_real_taker) or (taker2 <= 52.0) or (cvd_div_15 == "BEAR")

        if (
            boll_short_regime_ok
            and not bandwalk_up
            and not sqz_break_up
            and (deep_above_15 or deep_above_1h)
            and rsi15 >= 62.0
            and kdj_j0 >= 75.0
            and stabilizing_short
            and taker_ok_short
        ):
            above_pct = max(0.0, (max(price, float(c0["High"])) - bb_u15) / price * 100.0)
            swing_high = max(float(c0["High"]), float(c1["High"]), float(c2["High"]))
            risk_d = _clamp_risk_dist(price, max(swing_high - price + 0.35 * atr15, 1.3 * atr15))
            sl = _smart_round(price + risk_d)
            tp1 = _smart_round(min(bb_m15, price - 2.0 * risk_d))
            tp2 = _smart_round(min(bb_l15, price - 3.8 * risk_d))
            score = 78.0 + min(14.0, above_pct * 6.0) + (5.0 if deep_above_1h else 0.0) + (4.0 if upper_wick > body * 1.5 else 0.0)
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "BOLL_EXTREME_REVERSION",
                    "strategy_cn": "BOLL 深度破上轨摸顶",
                    "market_regime": regime if regime_filter_on else "RANGING",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": sl,
                    "take_profit_1": tp1,
                    "take_profit_2": tp2,
                    "confidence": int(min(94, round(score))),
                    "tag": f"BOLL破上轨(+{above_pct:.2f}%)",
                    "reason": f"Regime={regime} 下K线大幅冲破 BOLL 上轨({bb_u15:g}，偏离+{above_pct:.2f}%，%B={pct_b_15:.2f})且 RSI={rsi15:.0f}/J={kdj_j0:.0f} 超买滞涨，看回落回归中轨 {bb_m15:g}",
                }
            )

    # ------------------------------------------------------------------
    # Strategy 2 (NEW): SQUEEZE_VCP_BREAKOUT (Bollinger Squeeze + VCP Contraction Breakout)
    # ------------------------------------------------------------------
    if flags.get("squeeze_breakout", True):
        sqz_regime_ok = (eff_regime in ("SQUEEZE_COIL", "TRENDING_UP", "TRENDING_DOWN", "UNFILTERED")) or sqz_rel_15 or sqz_rel_1h
        if sqz_regime_ok and not (regime_filter_on and chop1h > 64.0 and ker1h < 0.20):
            recent_sqz_cnt = int(e15["squeeze_on"].iloc[-13:-1].sum()) if len(e15) >= 13 else int(e15["squeeze_on"].iloc[:-1].sum())
            prev_bw_pctile = float(c1["bb_width_pctile"]) if pd.notna(c1["bb_width_pctile"]) else 50.0
            coil_ok = (recent_sqz_cnt >= 3) or (prev_bw_pctile <= 25.0) or sqz_rel_15
            atr_recent6 = float(e15["atr14"].iloc[-7:-1].mean()) if len(e15) >= 7 else atr15
            atr_prior20 = float(e15["atr14"].iloc[-21:-1].mean()) if len(e15) >= 21 else atr15
            vcp_ok = atr_recent6 <= atr_prior20 * 1.05

            box_hi = float(e15["High"].iloc[-21:-1].max()) if len(e15) >= 21 else float(e15["High"].iloc[:-1].max())
            box_lo = float(e15["Low"].iloc[-21:-1].min()) if len(e15) >= 21 else float(e15["Low"].iloc[:-1].min())

            if coil_ok and vcp_ok and vol15 >= 1.45:
                # Long squeeze release breakout
                if (
                    (sqz_rel_15 or price > box_hi)
                    and pct_b_15 >= 0.85
                    and is_green
                    and sqz_mom_0 > 0
                    and sqz_mom_0 > sqz_mom_1
                    and upper_wick <= 0.45 * candle_rng
                    and price >= h_ema20 * 0.995
                    and bias_4h != "STRONG_BEAR"
                    and (not has_real_taker or taker2 >= 54.0)
                    and eff_regime != "TRENDING_DOWN"
                ):
                    risk_d = _clamp_risk_dist(price, max(price - bb_m15, 1.4 * atr15))
                    score = 82.0 + (5.0 if sqz_rel_15 else 0.0) + min(7.0, (vol15 - 1.2) * 5.0)
                    signals.append(
                        {
                            **_base_meta(),
                            "symbol": symbol,
                            "strategy": "SQUEEZE_VCP_BREAKOUT",
                            "strategy_cn": "布林挤压VCP向上突破",
                            "market_regime": "TRENDING_UP" if regime == "SQUEEZE_COIL" else regime,
                            "action": "OPEN_LONG",
                            "side": "LONG",
                            "order_type": "MARKET",
                            "entry_price": _smart_round(price),
                            "stop_loss": _smart_round(price - risk_d),
                            "take_profit_1": _smart_round(price + 2.2 * risk_d),
                            "take_profit_2": _smart_round(price + 4.8 * risk_d),
                            "confidence": int(min(95, round(score))),
                            "tag": f"Squeeze释放突破(量{vol15:.1f}x)",
                            "reason": f"15m 触发 Squeeze 收缩释放向上突破箱体(BB分位={prev_bw_pctile:.0f}%，SqzMom={sqz_mom_0:+.4g}递增，量比 {vol15:.1f}x)",
                        }
                    )
                # Short squeeze release breakdown
                elif (
                    (sqz_rel_15 or price < box_lo)
                    and pct_b_15 <= 0.15
                    and is_red
                    and sqz_mom_0 < 0
                    and sqz_mom_0 < sqz_mom_1
                    and lower_wick <= 0.45 * candle_rng
                    and price <= h_ema20 * 1.005
                    and bias_4h != "STRONG_BULL"
                    and (not has_real_taker or taker2 <= 46.0)
                    and eff_regime != "TRENDING_UP"
                ):
                    risk_d = _clamp_risk_dist(price, max(bb_m15 - price, 1.4 * atr15))
                    score = 82.0 + (5.0 if sqz_rel_15 else 0.0) + min(7.0, (vol15 - 1.2) * 5.0)
                    signals.append(
                        {
                            **_base_meta(),
                            "symbol": symbol,
                            "strategy": "SQUEEZE_VCP_BREAKOUT",
                            "strategy_cn": "布林挤压VCP向下跌破",
                            "market_regime": "TRENDING_DOWN" if regime == "SQUEEZE_COIL" else regime,
                            "action": "OPEN_SHORT",
                            "side": "SHORT",
                            "order_type": "MARKET",
                            "entry_price": _smart_round(price),
                            "stop_loss": _smart_round(price + risk_d),
                            "take_profit_1": _smart_round(price - 2.2 * risk_d),
                            "take_profit_2": _smart_round(price - 4.8 * risk_d),
                            "confidence": int(min(95, round(score))),
                            "tag": f"Squeeze释放跌破(量{vol15:.1f}x)",
                            "reason": f"15m 触发 Squeeze 收缩释放向下跌破箱体(BB分位={prev_bw_pctile:.0f}%，SqzMom={sqz_mom_0:+.4g}递减，量比 {vol15:.1f}x)",
                        }
                    )

    # ------------------------------------------------------------------
    # Strategy 3 (NEW): HOLY_GRAIL_FIRST_PULLBACK (ADX + EMA20/ZLEMA First Pullback + Force Index)
    # ------------------------------------------------------------------
    if flags.get("holy_grail_pullback", True):
        e9_15 = float(c0["ema9"]) if pd.notna(c0["ema9"]) else price
        e20_15 = float(c0["ema20"]) if pd.notna(c0["ema20"]) else price
        e50_15 = float(c0["ema50"]) if pd.notna(c0["ema50"]) else price

        # LONG Holy Grail First Pullback
        if (
            eff_regime in ("TRENDING_UP", "UNFILTERED")
            and bias_4h != "STRONG_BEAR"
            and (adx1h >= 24.0 or adx15 >= 26.0)
            and ker1h >= 0.25
            and h_close > h_ema20
            and price > e50_15
        ):
            pb_idx = _count_pullbacks_since_cross(e15, "LONG")
            recent_touch = (
                float(c1["Low"]) <= float(c1["ema20"]) * 1.003
                or float(c2["Low"]) <= float(c2["ema20"]) * 1.003
                or float(c3["Low"]) <= float(c3["ema20"]) * 1.003
                or fi2_1 < 0
                or fi2_2 < 0
            )
            if pb_idx in (1, 2) and recent_touch and price > e9_15 and price > e20_15 and price > float(c1["High"]) and fi2_0 > 0:
                if (not has_real_taker) or (taker2 >= 50.0):
                    pb_low = min(float(c0["Low"]), float(c1["Low"]), float(c2["Low"]))
                    risk_d = _clamp_risk_dist(price, max(price - pb_low + 0.35 * atr15, 1.35 * atr15))
                    score = 81.0 + (4.0 if pb_idx == 1 else 1.0) + min(6.0, max(0.0, adx1h - 24.0) * 0.4)
                    signals.append(
                        {
                            **_base_meta(),
                            "symbol": symbol,
                            "strategy": "HOLY_GRAIL_FIRST_PULLBACK",
                            "strategy_cn": f"圣杯首次回撤顺势做多(#{pb_idx})",
                            "market_regime": "TRENDING_UP",
                            "action": "OPEN_LONG",
                            "side": "LONG",
                            "order_type": "MARKET",
                            "entry_price": _smart_round(price),
                            "stop_loss": _smart_round(price - risk_d),
                            "take_profit_1": _smart_round(price + 2.1 * risk_d),
                            "take_profit_2": _smart_round(price + 4.5 * risk_d),
                            "confidence": int(min(94, round(score))),
                            "pullback_idx": pb_idx,
                            "tag": f"圣杯回撤#{pb_idx}(ADX={adx1h:.0f})",
                            "reason": f"1H强趋势(ADX={adx1h:.0f}/KER={ker1h:.2f})下第{pb_idx}次回踩EMA20企稳，ForceIndex(2)转正并上破前高",
                        }
                    )

        # SHORT Holy Grail First Pullback
        if (
            eff_regime in ("TRENDING_DOWN", "UNFILTERED")
            and bias_4h != "STRONG_BULL"
            and (adx1h >= 24.0 or adx15 >= 26.0)
            and ker1h >= 0.25
            and h_close < h_ema20
            and price < e50_15
        ):
            pb_idx = _count_pullbacks_since_cross(e15, "SHORT")
            recent_touch = (
                float(c1["High"]) >= float(c1["ema20"]) * 0.997
                or float(c2["High"]) >= float(c2["ema20"]) * 0.997
                or float(c3["High"]) >= float(c3["ema20"]) * 0.997
                or fi2_1 > 0
                or fi2_2 > 0
            )
            if pb_idx in (1, 2) and recent_touch and price < e9_15 and price < e20_15 and price < float(c1["Low"]) and fi2_0 < 0:
                if (not has_real_taker) or (taker2 <= 50.0):
                    pb_high = max(float(c0["High"]), float(c1["High"]), float(c2["High"]))
                    risk_d = _clamp_risk_dist(price, max(pb_high - price + 0.35 * atr15, 1.35 * atr15))
                    score = 81.0 + (4.0 if pb_idx == 1 else 1.0) + min(6.0, max(0.0, adx1h - 24.0) * 0.4)
                    signals.append(
                        {
                            **_base_meta(),
                            "symbol": symbol,
                            "strategy": "HOLY_GRAIL_FIRST_PULLBACK",
                            "strategy_cn": f"圣杯首次反弹顺势做空(#{pb_idx})",
                            "market_regime": "TRENDING_DOWN",
                            "action": "OPEN_SHORT",
                            "side": "SHORT",
                            "order_type": "MARKET",
                            "entry_price": _smart_round(price),
                            "stop_loss": _smart_round(price + risk_d),
                            "take_profit_1": _smart_round(price - 2.1 * risk_d),
                            "take_profit_2": _smart_round(price - 4.5 * risk_d),
                            "confidence": int(min(94, round(score))),
                            "pullback_idx": pb_idx,
                            "tag": f"圣杯反抽#{pb_idx}(ADX={adx1h:.0f})",
                            "reason": f"1H强空头(ADX={adx1h:.0f}/KER={ker1h:.2f})下第{pb_idx}次反抽EMA20受阻，ForceIndex(2)翻负并跌破前低",
                        }
                    )

    # ------------------------------------------------------------------
    # Strategy 4: MACD Golden/Death Cross Near Zero Line & Water-Above Continuation
    # ------------------------------------------------------------------
    macd_regime_ok = eff_regime in ("TRENDING_UP", "TRENDING_DOWN", "SQUEEZE_COIL", "UNFILTERED")
    if regime_filter_on and chop1h > 60.0 and ker1h < 0.22:
        macd_regime_ok = False

    if flags.get("macd_zero_cross", True) and macd_regime_ok:
        macd_1h = float(h0["macd"]) if pd.notna(h0["macd"]) else 0.0
        vwap15 = float(c0["vwap"]) if pd.notna(c0["vwap"]) else price
        for tf_name, cur_bar, prev_bar, prev2_bar, tf_atr in (
            ("15m", c0, c1, c2, atr15),
            ("1H", h0, h1, e1h.iloc[-3], atr1h),
        ):
            m0, s0, hist0 = float(cur_bar["macd"]), float(cur_bar["macd_signal"]), float(cur_bar["macd_hist"])
            m1, s1 = float(prev_bar["macd"]), float(prev_bar["macd_signal"])
            m2, s2 = float(prev2_bar["macd"]), float(prev2_bar["macd_signal"])
            near_zero = abs(m0) <= max(tf_atr * 0.70, price * 0.0045)
            water_above_long = (tf_name == "15m") and (macd_1h > 0.0) and (-0.5 * atr15 <= m0 <= 0.9 * atr15) and (price > vwap15 * 0.997)
            water_below_short = (tf_name == "15m") and (macd_1h < 0.0) and (-0.9 * atr15 <= m0 <= 0.5 * atr15) and (price < vwap15 * 1.003)

            tf_vol = float(cur_bar["vol_ratio"]) if pd.notna(cur_bar["vol_ratio"]) else 1.0
            tf_ema20 = float(cur_bar["ema20"]) if pd.notna(cur_bar["ema20"]) else price

            golden = ((m1 <= s1 and m0 > s0) or (m2 <= s2 and m1 > s1 and hist0 > float(prev_bar["macd_hist"]))) and hist0 > 0
            death = ((m1 >= s1 and m0 < s0) or (m2 >= s2 and m1 < s1 and hist0 < float(prev_bar["macd_hist"]))) and hist0 < 0

            if (
                golden
                and (near_zero or water_above_long)
                and price >= tf_ema20 * 0.995
                and rsi15 < 72
                and eff_regime != "TRENDING_DOWN"
                and bias_4h != "STRONG_BEAR"
            ):
                risk_d = _clamp_risk_dist(price, 1.55 * atr15)
                lbl_mode = "水上空中加油" if (water_above_long and not near_zero) else "零轴金叉"
                score = 80.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, max(0.0, (tf_vol - 1.0) * 8.0))
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_CROSS",
                        "strategy_cn": f"MACD {tf_name} {lbl_mode}",
                        "market_regime": "TRENDING_UP",
                        "action": "OPEN_LONG",
                        "side": "LONG",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price - risk_d),
                        "take_profit_1": _smart_round(price + 2.1 * risk_d),
                        "take_profit_2": _smart_round(price + 4.5 * risk_d),
                        "confidence": int(min(93, round(score))),
                        "tag": f"MACD-{tf_name}{lbl_mode}",
                        "reason": f"{tf_name} MACD {lbl_mode}(DIF={m0:.5g} 上穿 DEA={s0:.5g})，红柱转正且量比 {tf_vol:.1f}x，顺势启动建多",
                    }
                )
                break
            if (
                death
                and (near_zero or water_below_short)
                and price <= tf_ema20 * 1.005
                and rsi15 > 28
                and eff_regime != "TRENDING_UP"
                and bias_4h != "STRONG_BULL"
            ):
                risk_d = _clamp_risk_dist(price, 1.55 * atr15)
                lbl_mode = "水下二浪死叉" if (water_below_short and not near_zero) else "零轴死叉"
                score = 80.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, max(0.0, (tf_vol - 1.0) * 8.0))
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_CROSS",
                        "strategy_cn": f"MACD {tf_name} {lbl_mode}",
                        "market_regime": "TRENDING_DOWN",
                        "action": "OPEN_SHORT",
                        "side": "SHORT",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price + risk_d),
                        "take_profit_1": _smart_round(price - 2.1 * risk_d),
                        "take_profit_2": _smart_round(price - 4.5 * risk_d),
                        "confidence": int(min(93, round(score))),
                        "tag": f"MACD-{tf_name}{lbl_mode}",
                        "reason": f"{tf_name} MACD {lbl_mode}(DIF={m0:.5g} 下穿 DEA={s0:.5g})，绿柱转负且量比 {tf_vol:.1f}x，顺势破位建空",
                    }
                )
                break

    # ------------------------------------------------------------------
    # Strategy 4B: MACD Zero-Line Breakout / Breakdown (Regime-Gated)
    # ------------------------------------------------------------------
    if flags.get("macd_zero_breakout", True) and macd_regime_ok:
        for tf_name, cur_bar, prev_bar, prev2_bar in (
            ("15m", c0, c1, c2),
            ("1H", h0, h1, e1h.iloc[-3]),
        ):
            m0, hist0 = float(cur_bar["macd"]), float(cur_bar["macd_hist"])
            m1, m2 = float(prev_bar["macd"]), float(prev2_bar["macd"])
            tf_vol = float(cur_bar["vol_ratio"]) if pd.notna(cur_bar["vol_ratio"]) else 1.0
            tf_ema20 = float(cur_bar["ema20"]) if pd.notna(cur_bar["ema20"]) else price
            tf_ema200 = float(cur_bar["ema200"]) if pd.notna(cur_bar["ema200"]) else price

            break_up = ((m1 <= 0.0 and m0 > 0.0) or (m2 <= 0.0 and m1 > 0.0 and m0 > m1)) and hist0 > 0
            break_dn = ((m1 >= 0.0 and m0 < 0.0) or (m2 >= 0.0 and m1 < 0.0 and m0 < m1)) and hist0 < 0

            if (
                break_up
                and price > tf_ema20
                and price >= tf_ema200 * 0.992
                and tf_vol >= 1.15
                and rsi15 < 72
                and eff_regime != "TRENDING_DOWN"
                and bias_4h != "STRONG_BEAR"
            ):
                risk_d = _clamp_risk_dist(price, 1.65 * atr15)
                score = 81.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, (tf_vol - 1.0) * 7.0)
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_BREAKOUT",
                        "strategy_cn": f"MACD {tf_name} 突破0轴",
                        "market_regime": "TRENDING_UP",
                        "action": "OPEN_LONG",
                        "side": "LONG",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price - risk_d),
                        "take_profit_1": _smart_round(price + 2.2 * risk_d),
                        "take_profit_2": _smart_round(price + 4.6 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"MACD-{tf_name}上穿0轴",
                        "reason": f"{tf_name} MACD 强势突破 0 轴进入多头水域(DIF={m0:+.5g})，站稳 EMA20 且放量 {tf_vol:.1f}x，趋势确立建多",
                    }
                )
                break
            if (
                break_dn
                and price < tf_ema20
                and price <= tf_ema200 * 1.008
                and tf_vol >= 1.15
                and rsi15 > 28
                and eff_regime != "TRENDING_UP"
                and bias_4h != "STRONG_BULL"
            ):
                risk_d = _clamp_risk_dist(price, 1.65 * atr15)
                score = 81.0 + (6.0 if tf_name == "1H" else 2.0) + min(8.0, (tf_vol - 1.0) * 7.0)
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "MACD_ZERO_BREAKOUT",
                        "strategy_cn": f"MACD {tf_name} 跌破0轴",
                        "market_regime": "TRENDING_DOWN",
                        "action": "OPEN_SHORT",
                        "side": "SHORT",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price + risk_d),
                        "take_profit_1": _smart_round(price - 2.2 * risk_d),
                        "take_profit_2": _smart_round(price - 4.6 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"MACD-{tf_name}下穿0轴",
                        "reason": f"{tf_name} MACD 放量跌破 0 轴转入空头水域(DIF={m0:+.5g})，失守 EMA20 且放量 {tf_vol:.1f}x，趋势确立建空",
                    }
                )
                break

    # ------------------------------------------------------------------
    # Strategy 5: SUPERTREND_KDJ (Upgraded: AlphaTrend + SSL HMA(60) + QQE + MFI + VWAP + Taker)
    # ------------------------------------------------------------------
    st_regime_ok = eff_regime in ("TRENDING_UP", "TRENDING_DOWN", "UNFILTERED") or (
        eff_regime == "SQUEEZE_COIL" and ker15 >= 0.30 and vol15 >= 1.15
    )
    if flags.get("supertrend_kdj", True) and st_regime_ok:
        st_dir0, st_dir1 = int(c0["supertrend_dir"]), int(c1["supertrend_dir"])
        at_dir0, at_dir1 = int(c0["alphatrend_dir"]), int(c1["alphatrend_dir"])
        at_line0 = float(c0["alphatrend"]) if pd.notna(c0["alphatrend"]) else price
        hma60 = float(c0["hma60"]) if pd.notna(c0["hma60"]) else price
        qqe_hist0 = float(c0["qqe_hist"]) if pd.notna(c0["qqe_hist"]) else 0.0
        mfi15 = float(c0["mfi14"]) if pd.notna(c0["mfi14"]) else rsi15

        k0, d0, j0 = float(c0["kdj_k"]), float(c0["kdj_d"]), float(c0["kdj_j"])
        k1, d1 = float(c1["kdj_k"]), float(c1["kdj_d"])
        vwap15 = float(c0["vwap"])

        st_flip_bull = st_dir1 == -1 and st_dir0 == 1
        st_flip_bear = st_dir1 == 1 and st_dir0 == -1
        at_flip_bull = at_dir1 == -1 and at_dir0 == 1
        at_flip_bear = at_dir1 == 1 and at_dir0 == -1
        kdj_low_gold = (k1 <= d1 and k0 > d0) and (min(j0, float(c1["kdj_j"])) <= 12.0) and price >= vwap15 * 0.985 and at_dir0 == 1
        kdj_high_dead = (k1 >= d1 and k0 < d0) and (max(j0, float(c1["kdj_j"])) >= 88.0) and price <= vwap15 * 1.015 and at_dir0 == -1

        chop_h1_ok_long = (chop15 <= 60.0) or (h_close >= h_ema20)
        chop_h1_ok_short = (chop15 <= 60.0) or (h_close <= h_ema20)

        long_trigger = ((st_flip_bull or at_flip_bull) and vol15 >= 1.15) or (kdj_low_gold and taker3 >= 53.0)
        short_trigger = ((st_flip_bear or at_flip_bear) and vol15 >= 1.15) or (kdj_high_dead and taker3 <= 47.0)

        if (
            long_trigger
            and eff_regime != "TRENDING_DOWN"
            and bias_4h != "STRONG_BEAR"
            and chop_h1_ok_long
            and (qqe_hist0 > 0 or rsi15 > 52.0)
            and mfi15 >= 52.0
            and price >= hma60 * 0.998
            and price >= vwap15 * 0.995
            and ((not has_real_taker) or taker3 >= 53.0)
        ):
            sl_raw = max(price - at_line0, 1.45 * atr15) if (at_line0 > 0 and at_line0 < price) else 1.55 * atr15
            risk_d = _clamp_risk_dist(price, sl_raw)
            lbl = "AlphaTrend/SuperTrend翻多" if (st_flip_bull or at_flip_bull) else f"KDJ低位金叉(J={j0:.0f})"
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "SUPERTREND_KDJ",
                    "strategy_cn": lbl,
                    "market_regime": "TRENDING_UP" if (st_flip_bull or at_flip_bull) else regime,
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price - risk_d),
                    "take_profit_1": _smart_round(price + 2.2 * risk_d),
                    "take_profit_2": _smart_round(price + 4.6 * risk_d),
                    "confidence": int(min(94, round(82.0 + (4.0 if taker3 >= 55.0 else 0.0) + (3.0 if price >= vwap15 else 0.0)))),
                    "tag": lbl,
                    "reason": f"15m 触发 {lbl}，站稳 SSL-HMA60({hma60:g}) 与 VWAP({vwap15:g})，QQE={qqe_hist0:+.1f}/MFI={mfi15:.0f} 共振，主动买盘 {taker3:.1f}%",
                }
            )
        elif (
            short_trigger
            and eff_regime != "TRENDING_UP"
            and bias_4h != "STRONG_BULL"
            and chop_h1_ok_short
            and (qqe_hist0 < 0 or rsi15 < 48.0)
            and mfi15 <= 48.0
            and price <= hma60 * 1.002
            and price <= vwap15 * 1.005
            and ((not has_real_taker) or taker3 <= 47.0)
        ):
            sl_raw = max(at_line0 - price, 1.45 * atr15) if at_line0 > price else 1.55 * atr15
            risk_d = _clamp_risk_dist(price, sl_raw)
            lbl = "AlphaTrend/SuperTrend翻空" if (st_flip_bear or at_flip_bear) else f"KDJ高位死叉(J={j0:.0f})"
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "SUPERTREND_KDJ",
                    "strategy_cn": lbl,
                    "market_regime": "TRENDING_DOWN" if (st_flip_bear or at_flip_bear) else regime,
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price + risk_d),
                    "take_profit_1": _smart_round(price - 2.2 * risk_d),
                    "take_profit_2": _smart_round(price - 4.6 * risk_d),
                    "confidence": int(min(94, round(82.0 + (4.0 if taker3 <= 45.0 else 0.0) + (3.0 if price <= vwap15 else 0.0)))),
                    "tag": lbl,
                    "reason": f"15m 触发 {lbl}，跌破 SSL-HMA60({hma60:g}) 与 VWAP({vwap15:g})，QQE={qqe_hist0:+.1f}/MFI={mfi15:.0f} 共振，主动买盘仅 {taker3:.1f}%",
                }
            )

    # ------------------------------------------------------------------
    # Strategy 6 (NEW): SFP_LIQUIDITY_SWEEP (Causal Turtle Soup / Wyckoff Spring & Upthrust + CVD)
    # ------------------------------------------------------------------
    if flags.get("sfp_sweep", True):
        bull_sfp = bool(c0["bull_sfp"]) if pd.notna(c0["bull_sfp"]) else False
        bear_sfp = bool(c0["bear_sfp"]) if pd.notna(c0["bear_sfp"]) else False
        waterfall_bear = adx1h >= 32.0 and has_real_taker and taker_1h < 42.0 and cvd_div_15 != "BULL"
        squeeze_meltup = adx1h >= 32.0 and has_real_taker and taker_1h > 58.0 and cvd_div_15 != "BEAR"

        if bull_sfp and not waterfall_bear:
            absorption_ok = (
                (vol15 >= 1.45 and ((not has_real_taker) or taker2 >= 53.0))
                or (cvd_div_15 == "BULL")
                or (taker3 >= 55.0 and fi2_0 > 0)
            )
            if absorption_ok:
                sweep_lo = min(float(c0["Low"]), float(c1["Low"]))
                risk_d = _clamp_risk_dist(price, max(price - sweep_lo + 0.30 * atr15, 1.3 * atr15))
                score = 81.0 + (5.0 if cvd_div_15 == "BULL" else 0.0) + (4.0 if vol15 >= 1.6 else 0.0)
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "SFP_LIQUIDITY_SWEEP",
                        "strategy_cn": "SFP 向下流动性扫荡反转",
                        "market_regime": regime,
                        "action": "OPEN_LONG",
                        "side": "LONG",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price - risk_d),
                        "take_profit_1": _smart_round(price + 2.0 * risk_d),
                        "take_profit_2": _smart_round(price + 4.2 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"Bull-SFP({'CVD背离' if cvd_div_15 == 'BULL' else f'量{vol15:.1f}x'})",
                        "reason": f"15m 刺破前20根流动性池后收盘收回上方(Bullish SFP)，{'叠加看涨CVD吸收背离' if cvd_div_15 == 'BULL' else f'放量{vol15:.1f}x买盘吸收'}，防空头陷阱建多",
                    }
                )
        elif bear_sfp and not squeeze_meltup:
            distrib_ok = (
                (vol15 >= 1.45 and ((not has_real_taker) or taker2 <= 47.0))
                or (cvd_div_15 == "BEAR")
                or (taker3 <= 45.0 and fi2_0 < 0)
            )
            if distrib_ok:
                sweep_hi = max(float(c0["High"]), float(c1["High"]))
                risk_d = _clamp_risk_dist(price, max(sweep_hi - price + 0.30 * atr15, 1.3 * atr15))
                score = 81.0 + (5.0 if cvd_div_15 == "BEAR" else 0.0) + (4.0 if vol15 >= 1.6 else 0.0)
                signals.append(
                    {
                        **_base_meta(),
                        "symbol": symbol,
                        "strategy": "SFP_LIQUIDITY_SWEEP",
                        "strategy_cn": "SFP 向上流动性扫荡反转",
                        "market_regime": regime,
                        "action": "OPEN_SHORT",
                        "side": "SHORT",
                        "order_type": "MARKET",
                        "entry_price": _smart_round(price),
                        "stop_loss": _smart_round(price + risk_d),
                        "take_profit_1": _smart_round(price - 2.0 * risk_d),
                        "take_profit_2": _smart_round(price - 4.2 * risk_d),
                        "confidence": int(min(94, round(score))),
                        "tag": f"Bear-SFP({'CVD背离' if cvd_div_15 == 'BEAR' else f'量{vol15:.1f}x'})",
                        "reason": f"15m 上破前20根高点诱多后收盘跌回内部(Bearish SFP)，{'叠加看跌CVD派发背离' if cvd_div_15 == 'BEAR' else f'放量{vol15:.1f}x主动砸盘'}，构建高空",
                    }
                )

    # ------------------------------------------------------------------
    # Strategy 7: RSI_WICK_REVERSAL (Dual Mode: Connors RSI-2 Trend Pullback + RSI-14 Ranging Wick)
    # ------------------------------------------------------------------
    if flags.get("rsi_wick_reversal", True):
        prev_red = float(c1["Close"]) < float(c1["Open"])
        prev_green = float(c1["Close"]) > float(c1["Open"])
        bull_engulf = prev_red and is_green and float(c0["Close"]) > float(c1["Open"])
        bear_engulf = prev_green and is_red and float(c0["Close"]) < float(c1["Open"])
        bull_pin = lower_wick > max(body, price * 0.001) * 1.8 and upper_wick < lower_wick * 0.45
        bear_pin = upper_wick > max(body, price * 0.001) * 1.8 and lower_wick < upper_wick * 0.45

        # Mode 7B: Ranging RSI-14 High-Volume Wick / Engulfing Reversal
        ranging_rsi_ok = eff_regime in ("RANGING", "UNFILTERED")
        if ranging_rsi_ok and (rsi15 <= 32.0 or rsi1h <= 33.0) and vol15 >= 1.45 and (bull_pin or bull_engulf):
            risk_d = _clamp_risk_dist(price, max(price - float(c0["Low"]) + 0.3 * atr15, 1.3 * atr15))
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI超卖放量针反转",
                    "market_regime": regime if regime_filter_on else "RANGING",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price - risk_d),
                    "take_profit_1": _smart_round(price + 2.0 * risk_d),
                    "take_profit_2": _smart_round(price + 4.0 * risk_d),
                    "confidence": int(min(92, round(79.0 + min(10.0, (vol15 - 1.2) * 8.0)))),
                    "tag": f"RSI超卖({rsi15:.0f})+放量反转",
                    "reason": f"震荡市 RSI={rsi15:.0f} 超卖区出现{'长下影探底针' if bull_pin else '放量阳包阴'}（量比 {vol15:.1f}x），抄底反抽建多",
                }
            )
        elif ranging_rsi_ok and (rsi15 >= 68.0 or rsi1h >= 67.0) and vol15 >= 1.45 and (bear_pin or bear_engulf):
            risk_d = _clamp_risk_dist(price, max(float(c0["High"]) - price + 0.3 * atr15, 1.3 * atr15))
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI超买放量针反转",
                    "market_regime": regime if regime_filter_on else "RANGING",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price + risk_d),
                    "take_profit_1": _smart_round(price - 2.0 * risk_d),
                    "take_profit_2": _smart_round(price - 4.0 * risk_d),
                    "confidence": int(min(92, round(79.0 + min(10.0, (vol15 - 1.2) * 8.0)))),
                    "tag": f"RSI超买({rsi15:.0f})+放量反转",
                    "reason": f"震荡市 RSI={rsi15:.0f} 超买区出现{'长上影滞涨针' if bear_pin else '放量阴包阳'}（量比 {vol15:.1f}x），高空回调建空",
                }
            )
        # Mode 7A: Connors RSI-2 Trend Pullback
        elif (
            eff_regime in ("TRENDING_UP", "UNFILTERED")
            and bias_4h != "STRONG_BEAR"
            and h_close > h_ema50
            and h_close >= h_ema200 * 0.995
            and (rsi2_0 <= 12.0 or rsi2_1 <= 10.0)
            and (bull_pin or bull_engulf or (is_green and price > float(c1["Close"])))
            and ((not has_real_taker) or taker2 >= 50.0)
            and vol15 >= 1.10
        ):
            risk_d = _clamp_risk_dist(price, max(price - float(c0["Low"]) + 0.35 * atr15, 1.35 * atr15))
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI-2 顺势回调拐点",
                    "market_regime": "TRENDING_UP",
                    "action": "OPEN_LONG",
                    "side": "LONG",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price - risk_d),
                    "take_profit_1": _smart_round(price + 2.1 * risk_d),
                    "take_profit_2": _smart_round(price + 4.4 * risk_d),
                    "confidence": int(min(92, round(80.0 + min(8.0, (vol15 - 1.0) * 6.0)))),
                    "tag": f"RSI2顺势回调({rsi2_1:.0f}->{rsi2_0:.0f})",
                    "reason": f"1H多头趋势中 15m Connors RSI(2) 极度回撤后收出看涨拐点（量比 {vol15:.1f}x），顺势低吸建多",
                }
            )
        elif (
            eff_regime in ("TRENDING_DOWN", "UNFILTERED")
            and bias_4h != "STRONG_BULL"
            and h_close < h_ema50
            and h_close <= h_ema200 * 1.005
            and (rsi2_0 >= 88.0 or rsi2_1 >= 90.0)
            and (bear_pin or bear_engulf or (is_red and price < float(c1["Close"])))
            and ((not has_real_taker) or taker2 <= 50.0)
            and vol15 >= 1.10
        ):
            risk_d = _clamp_risk_dist(price, max(float(c0["High"]) - price + 0.35 * atr15, 1.35 * atr15))
            signals.append(
                {
                    **_base_meta(),
                    "symbol": symbol,
                    "strategy": "RSI_WICK_REVERSAL",
                    "strategy_cn": "RSI-2 顺势反抽拐点",
                    "market_regime": "TRENDING_DOWN",
                    "action": "OPEN_SHORT",
                    "side": "SHORT",
                    "order_type": "MARKET",
                    "entry_price": _smart_round(price),
                    "stop_loss": _smart_round(price + risk_d),
                    "take_profit_1": _smart_round(price - 2.1 * risk_d),
                    "take_profit_2": _smart_round(price - 4.4 * risk_d),
                    "confidence": int(min(92, round(80.0 + min(8.0, (vol15 - 1.0) * 6.0)))),
                    "tag": f"RSI2顺势反抽({rsi2_1:.0f}->{rsi2_0:.0f})",
                    "reason": f"1H空头趋势中 15m Connors RSI(2) 极度反抽后收出看跌拐点（量比 {vol15:.1f}x），顺势高空",
                }
            )

    # High-Win-Rate Precision Filters:
    # 1) Block signals fighting strong 1H waterfall bear / vertical bull trends (anti-falling-knife)
    # 2) Block signals fighting real Binance 3-bar Taker Buy Ratio (CVD) order flow
    vwap_all = float(c0["vwap"])
    filtered: list[dict[str, Any]] = []
    for sig in signals:
        if sig["side"] == "LONG":
            if h1_strong_bear:
                continue  # Never catch a falling knife during a strong 1H bear trend (ADX >= 24)
            if has_real_taker and taker3 < 47.0:
                continue  # Never buy while active market sellers still dominate > 53% of volume
            if taker3 >= 56.0:
                sig["confidence"] = min(96, sig["confidence"] + 4)
                sig["reason"] += f"；主动买盘强势({taker3:.0f}%)"
        else:
            if h1_strong_bull:
                continue  # Never short into a strong 1H bull squeeze (ADX >= 24)
            if has_real_taker and taker3 > 53.0:
                continue  # Never short while active market buyers still dominate > 53% of volume
            if taker3 <= 44.0:
                sig["confidence"] = min(96, sig["confidence"] + 4)
                sig["reason"] += f"；主动卖盘主导(买盘仅{taker3:.0f}%)"
        sig["vwap"] = _smart_round(vwap_all)
        sig["taker_buy_pct"] = round(taker3, 1)
        filtered.append(sig)

    filtered.sort(key=lambda s: s["confidence"], reverse=True)
    return filtered


_STRATEGY_FAMILY: dict[str, str] = {
    "SQUEEZE_VCP_BREAKOUT": "TREND",
    "HOLY_GRAIL_FIRST_PULLBACK": "TREND",
    "MACD_ZERO_CROSS": "TREND",
    "MACD_ZERO_BREAKOUT": "TREND",
    "SUPERTREND_KDJ": "TREND",
    "BOLL_EXTREME_REVERSION": "MEAN_REVERSION",
    "RSI_WICK_REVERSAL": "MEAN_REVERSION",
    "SFP_LIQUIDITY_SWEEP": "ORDERFLOW_REVERSAL",
}


def summarize_symbol_confluence(signals: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate triggered strategies with orthogonal-family deduplication (correlation discount).

    Correlated strategies within the same family (e.g., MACD_ZERO_CROSS + MACD_ZERO_BREAKOUT) keep only
    the highest-scoring member so same-source indicators cannot fabricate artificial confluence.
    """
    if not signals:
        return None

    longs = [s for s in signals if s.get("side") == "LONG"]
    shorts = [s for s in signals if s.get("side") == "SHORT"]
    long_fams = {_STRATEGY_FAMILY.get(s["strategy"], s["strategy"]) for s in longs}
    short_fams = {_STRATEGY_FAMILY.get(s["strategy"], s["strategy"]) for s in shorts}
    long_cnt = len(long_fams)
    short_cnt = len(short_fams)

    # If LONG and SHORT tie in orthogonal family count on the same candle, skip ambiguous whipsaw candle
    if long_cnt > 0 and short_cnt > 0 and long_cnt == short_cnt:
        return None

    chosen_list = longs if long_cnt > short_cnt else shorts
    chosen_list = sorted(chosen_list, key=lambda s: s["confidence"], reverse=True)

    # Keep strictly one highest-scoring representative per orthogonal family (correlation discount)
    seen_families: set[str] = set()
    orthogonal_sigs: list[dict[str, Any]] = []
    for s in chosen_list:
        fam = _STRATEGY_FAMILY.get(s["strategy"], s["strategy"])
        if fam not in seen_families:
            seen_families.add(fam)
            orthogonal_sigs.append(s)

    primary = dict(orthogonal_sigs[0])
    primary["data_source"] = worst_data_source(*(s.get("data_source") for s in orthogonal_sigs))
    confluence_count = len(orthogonal_sigs)
    cn_names = [s["strategy_cn"] for s in orthogonal_sigs]
    primary["confluence_count"] = confluence_count
    primary["confluence_strategies"] = cn_names
    primary["confluence_families"] = sorted(seen_families)
    primary["confluence_badge"] = f"{confluence_count}正交战法共振" if confluence_count >= 2 else "单类战法触发"

    if confluence_count >= 2:
        # Correlation-discounted boost (+3 per distinct orthogonal family instead of raw +5)
        primary["confidence"] = min(95, int(primary["confidence"]) + 3 * (confluence_count - 1))
        primary["strategy_cn"] = f"{confluence_count}正交战法共振({'+'.join(cn_names[:2])})"
        primary["tag"] = f"★{confluence_count}正交共振:" + "+".join(s["tag"] for s in orthogonal_sigs[:2])
        extra_reasons = "；".join(s["reason"] for s in orthogonal_sigs[1:3])
        primary["reason"] = f"【{confluence_count}类正交战法同向共振】{primary['reason']}；同步共振：{extra_reasons}"

    return primary


def evaluate_binance_coin_intelligence(
    signal: dict[str, Any],
    radar_item: dict[str, Any],
    derivatives: dict[str, Any],
    df_1h: pd.DataFrame | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, float, str]:
    """Validate an indicator signal against Binance liquidity, 15m funding window, Price x OI 4-quadrant & CVD."""
    side = signal["side"]
    strat = signal["strategy"]
    score = float(signal.get("confidence", 78))
    notes: list[str] = []

    qvol = float(radar_item.get("quote_volume_24h") or 0.0)
    if qvol > 0 and qvol < 20_000_000:
        return False, 0.0, f"币安 24H 合约成交额过低 (${qvol / 1e6:.1f}M < $20M)，防滑点跳过"
    if qvol >= 150_000_000:
        score += 3.0
        notes.append(f"24H成交额${qvol / 1e6:.0f}M充裕")
    elif 20_000_000 <= qvol < 50_000_000:
        notes.append(f"中等深度(${qvol / 1e6:.0f}M，建议max_lev<=10x)")

    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    pre_settlement_15m = (now_dt.hour in (7, 15, 23)) and (now_dt.minute >= 45)
    fr_limit = 0.04 if pre_settlement_15m else 0.06

    fr = derivatives.get("funding_rate_pct")
    fr_val = float(fr) if fr is not None else 0.0
    if fr is None:
        score -= 4.0
        notes.append("缺失资金费率数据(降权)")
    else:
        if side == "LONG" and fr_val >= fr_limit:
            win_tag = "结算前15m严苛窗" if pre_settlement_15m else "常态阈值"
            return False, 0.0, f"币安正费率过高({fr_val:+.4f}%>={fr_limit:.2f}%，{win_tag})多头极度拥挤，过滤防洗多"
        if side == "SHORT" and fr_val <= -fr_limit:
            win_tag = "结算前15m严苛窗" if pre_settlement_15m else "常态阈值"
            return False, 0.0, f"币安负费率过深({fr_val:+.4f}%<=-{fr_limit:.2f}%，{win_tag})空头极度拥挤，过滤防轧空"
        if side == "LONG" and fr_val <= -0.020:
            score += 5.0
            notes.append(f"深负费率({fr_val:+.4f}%)强轧空优势")
        elif side == "LONG" and fr_val < 0:
            score += 4.0
            notes.append(f"负费率({fr_val:+.4f}%)具轧空优势")
        elif side == "SHORT" and fr_val >= 0.030:
            score += 5.0
            notes.append(f"极端正费率({fr_val:+.4f}%)多头狂热利好挤仓")
        elif side == "SHORT" and fr_val > 0.02:
            score += 3.0
            notes.append(f"正费率({fr_val:+.4f}%)利好高空")
        else:
            notes.append(f"费率{fr_val:+.4f}%健康")

    # Compute 4H price delta for Price x OI 4-quadrant matrix
    dp_4h: float | None = None
    if df_1h is not None and len(df_1h) >= 5:
        p4_ago = float(df_1h["Close"].iloc[-5])
        p_now = float(df_1h["Close"].iloc[-1])
        if p4_ago > 0:
            dp_4h = (p_now - p4_ago) / p4_ago * 100.0
    elif radar_item.get("change_4h_pct") is not None:
        dp_4h = float(radar_item["change_4h_pct"])
    elif derivatives.get("price_change_4h_pct") is not None:
        dp_4h = float(derivatives["price_change_4h_pct"])

    cvd_div = str(signal.get("cvd_div") or radar_item.get("cvd_div") or "NONE")
    taker_pct = float(signal.get("taker_buy_pct", 50.0))
    is_trend = strat in (
        "MACD_ZERO_CROSS",
        "MACD_ZERO_BREAKOUT",
        "SQUEEZE_VCP_BREAKOUT",
        "HOLY_GRAIL_FIRST_PULLBACK",
        "SUPERTREND_KDJ",
    )
    is_reversion = strat in ("BOLL_EXTREME_REVERSION", "SFP_LIQUIDITY_SWEEP", "RSI_WICK_REVERSAL")

    oi_chg = derivatives.get("oi_change_4h_pct")
    if oi_chg is None:
        score -= 3.0
        notes.append("缺失OI数据(降权)")
    else:
        oi_val = float(oi_chg)
        if dp_4h is not None and abs(dp_4h) > 0.8:
            # Price x OI 4-Quadrant Matrix
            if dp_4h > 0.8 and oi_val >= 2.0:  # Q1: 真多头进场
                if side == "LONG":
                    score += 5.0
                    notes.append(f"Q1真多头进场(4H价{dp_4h:+.1f}%/OI{oi_val:+.1f}%)")
                    if fr is not None and fr_val < 0:
                        score += 4.0
                        notes.append("负费率健康轧空")
                elif is_trend:
                    score -= 4.0
                    notes.append(f"Q1多头增仓({oi_val:+.1f}%)逆势谨慎")
            elif dp_4h > 0.8 and oi_val <= -2.5:  # Q2: 空头回补反弹
                if side == "LONG" and is_trend:
                    score -= 6.0
                    notes.append(f"Q2空头回补假涨(OI{oi_val:+.1f}%无新买盘)")
                elif side == "SHORT" and is_reversion:
                    score += 4.0
                    notes.append(f"Q2空头回补尾声利好高空(OI{oi_val:+.1f}%)")
            elif dp_4h < -0.8 and oi_val >= 2.0:  # Q3: 真空头砸盘 / 蓄势轧空
                if side == "SHORT":
                    score += 5.0
                    notes.append(f"Q3真空头增仓砸盘(4H价{dp_4h:+.1f}%/OI{oi_val:+.1f}%)")
                elif side == "LONG" and fr is not None and fr_val <= -0.025 and cvd_div == "BULL":
                    score += 7.0
                    notes.append("Q3极端负费率+CVD背离轧空反转")
                elif side == "LONG" and is_trend:
                    score -= 4.0
                    notes.append(f"Q3空头增仓压制(OI{oi_val:+.1f}%)")
            elif dp_4h < -0.8 and oi_val <= -3.0:  # Q4: 多头踩踏清算
                if side == "SHORT" and is_trend:
                    score -= 6.0
                    notes.append(f"Q4多头踩踏尾声(OI{oi_val:+.1f}%不宜追空)")
                elif side == "LONG" and is_reversion and taker_pct >= 50.0:
                    score += 5.0
                    notes.append(f"Q4多头出清+买盘吸收({taker_pct:.0f}%)利好抄底")
        else:
            if is_trend:
                if oi_val >= 1.5:
                    score += 4.0
                    notes.append(f"4H OI增{oi_val:+.1f}%真资金进场")
                elif oi_val <= -5.0:
                    score -= 5.0
                    notes.append(f"OI流出{oi_val:+.1f}%")

    if side == "LONG" and cvd_div == "BULL":
        score += 4.0
        notes.append("看涨CVD吸收背离")
    elif side == "SHORT" and cvd_div == "BEAR":
        score += 4.0
        notes.append("看跌CVD派发背离")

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
    if circ < 0.25 and not (is_trend and str(signal.get("detected_regime", "")) in ("TRENDING_UP", "TRENDING_DOWN")):
        score -= 5.0
        notes.append(f"低流通高FDV({circ * 100:.0f}%)防解锁插针")

    final_score = round(min(98.0, max(0.0, score)), 1)
    passed = final_score >= 81.0
    summary = " · ".join(notes) if notes else "币安资金面校验通过"
    return passed, final_score, summary
