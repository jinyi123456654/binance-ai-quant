"""Pure NumPy/Pandas technical indicators and automated Support/Resistance level detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_macd(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema12 = compute_ema(series, 12)
    ema26 = compute_ema(series, 26)
    macd = ema12 - ema26
    signal = compute_ema(macd, 9)
    hist = macd - signal
    return macd, signal, hist


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(df, period).replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)


def compute_bollinger(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower


def compute_vwap(df: pd.DataFrame, window: int = 24) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, np.nan)
    pv = (tp * vol).rolling(window, min_periods=1).sum()
    vv = vol.rolling(window, min_periods=1).sum()
    return (pv / vv).fillna(df["Close"])


def compute_kdj(df: pd.DataFrame, n: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    low_n = df["Low"].rolling(n, min_periods=1).min()
    high_n = df["High"].rolling(n, min_periods=1).max()
    rsv = ((df["Close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100.0).fillna(50.0)
    k = rsv.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    d = k.ewm(alpha=1.0 / 3.0, adjust=False).mean()
    j = 3.0 * k - 2.0 * d
    return k, d, j


def compute_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> tuple[pd.Series, pd.Series]:
    atr = compute_atr(df, period).bfill().fillna(df["Close"] * 0.01)
    hl2 = (df["High"] + df["Low"]) / 2.0
    upper_basic = (hl2 + mult * atr).to_numpy(dtype=float)
    lower_basic = (hl2 - mult * atr).to_numpy(dtype=float)
    close = df["Close"].to_numpy(dtype=float)
    n = len(df)
    upper = upper_basic.copy()
    lower = lower_basic.copy()
    direction = np.ones(n, dtype=int)  # 1 = BULL, -1 = BEAR
    st = np.zeros(n, dtype=float)
    for i in range(1, n):
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < lower[i] else 1
        else:
            direction[i] = 1 if close[i] > upper[i] else -1
        st[i] = lower[i] if direction[i] == 1 else upper[i]
    if n > 0:
        st[0] = lower[0]
    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Attach standard + crypto-pro indicator columns onto a copy of OHLCV DataFrame."""
    out = df.copy()
    close = out["Close"]
    out["ema9"] = compute_ema(close, 9)
    out["ema20"] = compute_ema(close, 20)
    out["ema50"] = compute_ema(close, 50)
    out["ema200"] = compute_ema(close, min(200, max(50, len(out) - 1)))
    out["rsi14"] = compute_rsi(close, 14)
    out["macd"], out["macd_signal"], out["macd_hist"] = compute_macd(close)
    out["atr14"] = compute_atr(out, 14)
    out["adx14"] = compute_adx(out, 14)
    out["bb_upper"], out["bb_mid"], out["bb_lower"] = compute_bollinger(close, 20, 2.0)
    out["vwap"] = compute_vwap(out, 24)
    out["kdj_k"], out["kdj_d"], out["kdj_j"] = compute_kdj(out, 9)
    out["supertrend"], out["supertrend_dir"] = compute_supertrend(out, 10, 3.0)
    out["vol_ma20"] = out["Volume"].rolling(20, min_periods=1).mean()
    out["vol_ratio"] = out["Volume"] / out["vol_ma20"].replace(0, np.nan)
    if "taker_buy_base" in out.columns:
        out["taker_buy_pct"] = (out["taker_buy_base"] / out["Volume"].replace(0, np.nan) * 100.0).clip(0.0, 100.0).fillna(50.0)
    else:
        out["taker_buy_pct"] = 50.0
    return out


def detect_support_resistance(df: pd.DataFrame, max_levels: int = 3) -> dict[str, Any]:
    """Identify clustered Support & Resistance zones from swing pivots + Volume Profile POC."""
    if len(df) < 15:
        price = float(df["Close"].iloc[-1])
        return {"supports": [round(price * 0.98, 6)], "resistances": [round(price * 1.02, 6)], "poc": round(price, 6)}

    price = float(df["Close"].iloc[-1])
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    pivots: list[tuple[float, float]] = []  # (level, weight)
    window = 3
    for i in range(window, len(df) - window):
        if highs[i] == np.max(highs[i - window : i + window + 1]):
            pivots.append((float(highs[i]), 1.5))
        if lows[i] == np.min(lows[i - window : i + window + 1]):
            pivots.append((float(lows[i]), 1.5))

    # Add recent 24-bar and 60-bar highs/lows
    pivots.append((float(np.max(highs[-24:])), 2.0))
    pivots.append((float(np.min(lows[-24:])), 2.0))
    if len(df) >= 60:
        pivots.append((float(np.max(highs[-60:])), 2.5))
        pivots.append((float(np.min(lows[-60:])), 2.5))

    # Volume Profile Point of Control (POC)
    bins = 24
    lo_all, hi_all = float(np.min(lows[-80:])), float(np.max(highs[-80:]))
    poc = price
    if hi_all > lo_all:
        edges = np.linspace(lo_all, hi_all, bins + 1)
        vol_hist = np.zeros(bins)
        for c, v in zip(closes[-80:], vols[-80:]):
            idx = min(bins - 1, max(0, int((c - lo_all) / (hi_all - lo_all) * bins)))
            vol_hist[idx] += v
        poc_bin = int(np.argmax(vol_hist))
        poc = float((edges[poc_bin] + edges[poc_bin + 1]) / 2.0)
        pivots.append((poc, 2.2))

    # Cluster nearby pivots within 0.65% tolerance
    tolerance = 0.0065
    pivots.sort(key=lambda x: x[0])
    clusters: list[dict[str, float]] = []
    for level, weight in pivots:
        if not clusters or abs(level - clusters[-1]["level"]) / max(clusters[-1]["level"], 1e-9) > tolerance:
            clusters.append({"level": level, "weight": weight, "touches": 1.0})
        else:
            prev = clusters[-1]
            total_w = prev["weight"] + weight
            prev["level"] = (prev["level"] * prev["weight"] + level * weight) / total_w
            prev["weight"] = total_w
            prev["touches"] += 1.0

    supports = [c for c in clusters if c["level"] < price * 0.998]
    resistances = [c for c in clusters if c["level"] > price * 1.002]

    # Sort closest & strongest
    supports.sort(key=lambda c: (abs(price - c["level"]) / price) - 0.008 * min(c["weight"], 6.0))
    resistances.sort(key=lambda c: (abs(c["level"] - price) / price) - 0.008 * min(c["weight"], 6.0))

    fmt = _smart_round
    sup_levels = sorted([fmt(c["level"]) for c in supports[:max_levels]], reverse=True)
    res_levels = sorted([fmt(c["level"]) for c in resistances[:max_levels]])
    return {
        "supports": sup_levels,
        "resistances": res_levels,
        "poc": fmt(poc),
        "nearest_support": sup_levels[0] if sup_levels else fmt(price * 0.975),
        "nearest_resistance": res_levels[0] if res_levels else fmt(price * 1.025),
    }


def detect_candle_patterns(df: pd.DataFrame) -> list[str]:
    """Identify recent high-signal candlestick structures on the last 2 closed/latest candles."""
    if len(df) < 3:
        return []
    patterns: list[str] = []
    prev = df.iloc[-2]
    curr = df.iloc[-1]

    body_curr = abs(curr["Close"] - curr["Open"])
    range_curr = max(curr["High"] - curr["Low"], 1e-9)
    upper_wick = curr["High"] - max(curr["Open"], curr["Close"])
    lower_wick = min(curr["Open"], curr["Close"]) - curr["Low"]

    if lower_wick > body_curr * 2.1 and upper_wick < range_curr * 0.25:
        patterns.append("看涨长下影针(Bullish Pin Bar)")
    if upper_wick > body_curr * 2.1 and lower_wick < range_curr * 0.25:
        patterns.append("看跌长上影针(Bearish Shooting Star)")

    prev_bull = prev["Close"] > prev["Open"]
    curr_bull = curr["Close"] > curr["Open"]
    if not prev_bull and curr_bull and curr["Close"] > prev["Open"] and curr["Open"] <= prev["Close"]:
        patterns.append("看涨吞没(Bullish Engulfing)")
    if prev_bull and not curr_bull and curr["Close"] < prev["Open"] and curr["Open"] >= prev["Close"]:
        patterns.append("看跌吞没(Bearish Engulfing)")

    # Range breakout
    recent_high = float(df["High"].iloc[-21:-1].max()) if len(df) >= 21 else float(df["High"].max())
    recent_low = float(df["Low"].iloc[-21:-1].min()) if len(df) >= 21 else float(df["Low"].min())
    if curr["Close"] > recent_high:
        patterns.append("放量向上突破20周期前高" if curr.get("vol_ratio", 1.0) > 1.3 else "向上突破20周期前高")
    elif curr["Close"] < recent_low:
        patterns.append("放量向下跌破20周期前低" if curr.get("vol_ratio", 1.0) > 1.3 else "向下跌破20周期前低")

    return patterns


def summarize_timeframe(df: pd.DataFrame, tf_label: str) -> dict[str, Any]:
    """Produce a compact, unambiguous numeric summary for LLM consumption."""
    edf = enrich_dataframe(df)
    last = edf.iloc[-1]
    prev = edf.iloc[-2] if len(edf) > 1 else last
    price = float(last["Close"])
    atr = float(last["atr14"])
    atr_pct = (atr / price * 100.0) if price > 0 else 1.0
    sr = detect_support_resistance(edf, max_levels=3)

    ema20 = float(last["ema20"])
    ema50 = float(last["ema50"])
    ema200 = float(last["ema200"])

    if price > ema20 > ema50 and ema50 >= ema200 * 0.995:
        ema_alignment = "多头排列(Bullish)"
    elif price < ema20 < ema50 and ema50 <= ema200 * 1.005:
        ema_alignment = "空头排列(Bearish)"
    else:
        ema_alignment = "均线纠缠震荡(Mixed)"

    bb_width_pct = (
        (float(last["bb_upper"]) - float(last["bb_lower"])) / max(float(last["bb_mid"]), 1e-9) * 100.0
        if pd.notna(last["bb_upper"]) and pd.notna(last["bb_lower"])
        else 0.0
    )

    ns = sr["nearest_support"]
    nr = sr["nearest_resistance"]
    dist_sup_pct = round((price - ns) / price * 100.0, 2) if price > 0 else 0.0
    dist_res_pct = round((nr - price) / price * 100.0, 2) if price > 0 else 0.0

    bb_upper_v = float(last["bb_upper"]) if pd.notna(last["bb_upper"]) else price * 1.02
    bb_lower_v = float(last["bb_lower"]) if pd.notna(last["bb_lower"]) else price * 0.98
    bb_mid_v = float(last["bb_mid"]) if pd.notna(last["bb_mid"]) else price
    bb_pct_b = round((price - bb_lower_v) / max(bb_upper_v - bb_lower_v, 1e-9), 3)

    macd_v = float(last["macd"])
    prev_macd_v = float(prev["macd"])
    near_zero = abs(macd_v) <= max(atr * 0.70, price * 0.0045)
    macd_cross = "无交叉"
    if prev_macd_v <= 0 and macd_v > 0:
        macd_cross = "刚上穿0轴"
    elif prev_macd_v >= 0 and macd_v < 0:
        macd_cross = "刚下穿0轴"
    elif prev["macd"] <= prev["macd_signal"] and last["macd"] > last["macd_signal"]:
        macd_cross = "零轴附近金叉" if near_zero else "刚金叉"
    elif prev["macd"] >= prev["macd_signal"] and last["macd"] < last["macd_signal"]:
        macd_cross = "零轴附近死叉" if near_zero else "刚死叉"
    elif last["macd_hist"] > 0:
        macd_cross = "多头动能区"
    else:
        macd_cross = "空头动能区"

    st_dir_cur = int(last["supertrend_dir"]) if pd.notna(last["supertrend_dir"]) else 1
    st_dir_prev = int(prev["supertrend_dir"]) if pd.notna(prev["supertrend_dir"]) else st_dir_cur
    st_flip = "翻多" if (st_dir_prev == -1 and st_dir_cur == 1) else ("翻空" if (st_dir_prev == 1 and st_dir_cur == -1) else "")
    taker3 = round(float(edf["taker_buy_pct"].tail(3).mean()), 1) if "taker_buy_pct" in edf.columns else 50.0

    return {
        "timeframe": tf_label,
        "price": _smart_round(price),
        "ema20": _smart_round(ema20),
        "ema50": _smart_round(ema50),
        "ema200": _smart_round(ema200),
        "ema_alignment": ema_alignment,
        "rsi14": round(float(last["rsi14"]), 1),
        "adx14": round(float(last["adx14"]), 1),
        "atr14": _smart_round(atr),
        "atr_pct": round(atr_pct, 2),
        "macd_state": macd_cross,
        "macd": round(macd_v, 6),
        "macd_hist": round(float(last["macd_hist"]), 6),
        "bb_upper": _smart_round(bb_upper_v),
        "bb_mid": _smart_round(bb_mid_v),
        "bb_lower": _smart_round(bb_lower_v),
        "bb_pct_b": bb_pct_b,
        "bb_width_pct": round(bb_width_pct, 2),
        "vwap": _smart_round(float(last["vwap"]) if pd.notna(last["vwap"]) else price),
        "kdj_k": round(float(last["kdj_k"]) if pd.notna(last["kdj_k"]) else 50.0, 1),
        "kdj_d": round(float(last["kdj_d"]) if pd.notna(last["kdj_d"]) else 50.0, 1),
        "kdj_j": round(float(last["kdj_j"]) if pd.notna(last["kdj_j"]) else 50.0, 1),
        "supertrend_dir": "BULL" if st_dir_cur == 1 else "BEAR",
        "supertrend_flip": st_flip,
        "taker_buy_pct": taker3,
        "vol_ratio": round(float(last["vol_ratio"]) if pd.notna(last["vol_ratio"]) else 1.0, 2),
        "supports": sr["supports"],
        "resistances": sr["resistances"],
        "poc": sr["poc"],
        "nearest_support": ns,
        "nearest_resistance": nr,
        "dist_to_support_pct": dist_sup_pct,
        "dist_to_resistance_pct": dist_res_pct,
        "patterns": detect_candle_patterns(edf),
    }


def _smart_round(val: float) -> float:
    if val == 0 or not np.isfinite(val):
        return 0.0
    av = abs(val)
    if av >= 1000:
        return round(val, 2)
    if av >= 10:
        return round(val, 3)
    if av >= 0.5:
        return round(val, 4)
    return round(val, 6)
