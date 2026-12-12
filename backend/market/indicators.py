"""Pure NumPy/Pandas causal technical indicators and automated Support/Resistance level detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=max(1, int(span)), adjust=False).mean()


def _compute_wma(series: pd.Series, period: int) -> pd.Series:
    """Pure causal Weighted Moving Average with backward-only rolling window."""
    p = max(1, int(period))
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    out = np.empty(n, dtype=float)
    weights = np.arange(1, p + 1, dtype=float)
    for i in range(n):
        start = max(0, i - p + 1)
        window = vals[start : i + 1]
        valid = np.isfinite(window)
        if not np.any(valid):
            out[i] = np.nan
        else:
            w = weights[: len(window)][valid]
            out[i] = float(np.dot(window[valid], w) / w.sum())
    return pd.Series(out, index=series.index)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI with exact boundary handling (avg_loss=0 -> 100, avg_gain=0 -> 0) and NaN warmup."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    pure_up = (avg_loss == 0.0) & (avg_gain > 0.0)
    pure_dn = (avg_gain == 0.0) & (avg_loss > 0.0)
    return rsi.mask(pure_up, 100.0).mask(pure_dn, 0.0).mask(both_zero, 50.0)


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


def compute_adx_di(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder ADX(14) together with +DI and -DI directional lines (purely causal)."""
    if df.empty:
        empty = pd.Series(dtype=float, index=df.index)
        return empty, empty.copy(), empty.copy()
    up_move = df["High"].diff()
    down_move = -df["Low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(df, period).replace(0, np.nan)
    plus_di = (100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr).fillna(0.0)
    minus_di = (100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr).fillna(0.0)
    dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0)
    return adx, plus_di, minus_di


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return compute_adx_di(df, period)[0]


def compute_ker(series: pd.Series, period: int = 14) -> pd.Series:
    """Kaufman Efficiency Ratio (KER) in [0, 1] measuring directional signal-to-noise ratio."""
    p = max(1, int(period))
    direction = (series - series.shift(p)).abs()
    volatility = series.diff().abs().rolling(p, min_periods=p).sum()
    ker = (direction / volatility.replace(0, np.nan)).fillna(0.0).clip(0.0, 1.0)
    return ker


def compute_chop(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Choppiness Index (CHOP) in [0, 100]: >61.8 choppy consolidation, <38.2 strong trend."""
    p = max(2, int(period))
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_sum = tr.rolling(p, min_periods=p).sum()
    hh = df["High"].rolling(p, min_periods=p).max()
    ll = df["Low"].rolling(p, min_periods=p).min()
    rng = (hh - ll).replace(0, np.nan)
    ratio = (tr_sum / rng).clip(lower=1.0)
    chop = (100.0 * np.log10(ratio) / np.log10(float(p))).clip(0.0, 100.0)
    return chop.fillna(50.0)


def compute_kama(series: pd.Series, er_period: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman Adaptive Moving Average (KAMA), strictly causal."""
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    if n == 0:
        return pd.Series(dtype=float, index=series.index)
    er = compute_ker(series, er_period).to_numpy(dtype=float)
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    out = np.empty(n, dtype=float)
    out[0] = vals[0] if np.isfinite(vals[0]) else 0.0
    for i in range(1, n):
        if not np.isfinite(vals[i]):
            out[i] = out[i - 1]
        else:
            out[i] = out[i - 1] + sc[i] * (vals[i] - out[i - 1])
    return pd.Series(out, index=series.index)


def compute_hma(series: pd.Series, period: int = 55) -> pd.Series:
    """Hull Moving Average (HMA), purely causal."""
    p = max(2, int(period))
    half_p = max(1, p // 2)
    sqrt_p = max(1, int(np.sqrt(p)))
    raw = 2.0 * _compute_wma(series, half_p) - _compute_wma(series, p)
    return _compute_wma(raw, sqrt_p)


def compute_zlema(series: pd.Series, period: int = 21) -> pd.Series:
    """Zero-Lag EMA (ZLEMA), purely causal without lookahead backfill."""
    p = max(1, int(period))
    lag = max(0, (p - 1) // 2)
    shifted = series.shift(lag).where(series.shift(lag).notna(), series)
    de_lagged = 2.0 * series - shifted
    return compute_ema(de_lagged, p)


def compute_bollinger(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower


def compute_keltner(df: pd.DataFrame, period: int = 20, mult: float = 1.5) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner Channel using EMA(period) midline and Wilder ATR(period) bands."""
    mid = compute_ema(df["Close"], period)
    atr = compute_atr(df, period)
    upper = mid + mult * atr
    lower = mid - mult * atr
    return upper, mid, lower


def compute_squeeze_momentum(
    df: pd.DataFrame,
    bb_len: int = 20,
    bb_mult: float = 2.0,
    kc_len: int = 20,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """LazyBear / Carter Bollinger-vs-Keltner Squeeze + Linear Regression Momentum Oscillator."""
    n = len(df)
    close = df["Close"]
    bb_upper, bb_mid, bb_lower = compute_bollinger(close, bb_len, bb_mult)
    kc_upper, _, kc_lower = compute_keltner(df, kc_len, kc_mult)

    squeeze_on = ((bb_lower > kc_lower) & (bb_upper < kc_upper)).fillna(False).astype(bool)
    prev_sqz_cnt = squeeze_on.astype(int).shift(1).rolling(5, min_periods=1).sum().fillna(0)
    squeeze_release = ((~squeeze_on) & (prev_sqz_cnt >= 3)).fillna(False).astype(bool)

    raw_bw = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan) * 100.0
    bb_width_pct = raw_bw.fillna(0.0)

    # Causal rolling percentile rank over trailing 100 bars
    bw_vals = raw_bw.to_numpy(dtype=float)
    pctile_arr = np.full(n, 50.0, dtype=float)
    for i in range(n):
        cur = bw_vals[i]
        if not np.isfinite(cur):
            continue
        win = bw_vals[max(0, i - 99) : i + 1]
        valid = win[np.isfinite(win)]
        if len(valid) >= 5:
            pctile_arr[i] = float(np.mean(valid <= cur) * 100.0)

    # Linear regression momentum oscillator: endpoint of OLS fit on (Close - avg(DonchianMid, SMA))
    hh = df["High"].rolling(kc_len, min_periods=1).max()
    ll = df["Low"].rolling(kc_len, min_periods=1).min()
    donchian_mid = (hh + ll) / 2.0
    sma = close.rolling(kc_len, min_periods=1).mean()
    delta_vals = (close - (donchian_mid + sma) / 2.0).to_numpy(dtype=float)

    sqz_mom = np.zeros(n, dtype=float)
    x = np.arange(kc_len, dtype=float)
    x_mean = (kc_len - 1) / 2.0
    x_cent = x - x_mean
    denom = float(np.sum(x_cent ** 2))
    if kc_len >= 2 and denom > 0:
        for i in range(kc_len - 1, n):
            y = delta_vals[i - kc_len + 1 : i + 1]
            if np.all(np.isfinite(y)):
                y_mean = float(np.mean(y))
                slope = float(np.dot(x_cent, y - y_mean) / denom)
                sqz_mom[i] = y_mean + slope * (kc_len - 1 - x_mean)

    return pd.DataFrame(
        {
            "squeeze_on": squeeze_on.values,
            "squeeze_release": squeeze_release.values,
            "sqz_mom": sqz_mom,
            "bb_width_pct": bb_width_pct.values,
            "bb_width_pctile": pctile_arr,
        },
        index=df.index,
    )


def _compute_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index (MFI); falls back causally to RSI(period) when volume is zero."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].astype(float)
    rmf = tp * vol
    tp_diff = tp.diff()
    pos_mf = pd.Series(np.where(tp_diff > 0, rmf, 0.0), index=df.index).rolling(period, min_periods=1).sum()
    neg_mf = pd.Series(np.where(tp_diff < 0, rmf, 0.0), index=df.index).rolling(period, min_periods=1).sum()

    rsi_fallback = compute_rsi(df["Close"], period).to_numpy(dtype=float)
    pos_arr = pos_mf.to_numpy(dtype=float)
    neg_arr = neg_mf.to_numpy(dtype=float)
    mfi = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        tot = pos_arr[i] + neg_arr[i]
        if tot <= 0 or not np.isfinite(tot):
            mfi[i] = rsi_fallback[i]
        elif neg_arr[i] <= 0:
            mfi[i] = 100.0
        else:
            mfi[i] = 100.0 - 100.0 / (1.0 + pos_arr[i] / neg_arr[i])
    return pd.Series(mfi, index=df.index)


def compute_alphatrend(df: pd.DataFrame, period: int = 14, coeff: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """Kivanc Ozbilgic AlphaTrend: MFI-gated ATR trailing ratchet line + non-repainting direction (+1/-1)."""
    n = len(df)
    if n == 0:
        empty = pd.Series(dtype=float, index=df.index)
        return empty, empty.copy()

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_sma = tr.rolling(period, min_periods=1).mean().to_numpy(dtype=float)
    mfi = _compute_mfi(df, period).to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)

    up_t = lows - coeff * atr_sma
    down_t = highs + coeff * atr_sma

    at = np.empty(n, dtype=float)
    direction = np.ones(n, dtype=int)
    at[0] = up_t[0] if mfi[0] >= 50.0 else down_t[0]
    direction[0] = 1 if mfi[0] >= 50.0 else -1

    for i in range(1, n):
        if mfi[i] >= 50.0:
            at[i] = max(at[i - 1], up_t[i])
        else:
            at[i] = min(at[i - 1], down_t[i])

        if i >= 2:
            if at[i] > at[i - 2]:
                direction[i] = 1
            elif at[i] < at[i - 2]:
                direction[i] = -1
            else:
                direction[i] = direction[i - 1]
        else:
            direction[i] = 1 if at[i] >= at[i - 1] else -1

    return pd.Series(at, index=df.index), pd.Series(direction, index=df.index)


def compute_qqe_mod(
    series: pd.Series,
    rsi_len: int = 6,
    smooth: int = 5,
    factor: float = 3.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """QQE Mod simplified orthogonal momentum filter returning (qqe_hist, fast_tl, qqe_thresh)."""
    n = len(series)
    if n == 0:
        empty = pd.Series(dtype=float, index=series.index)
        return empty, empty.copy(), empty.copy()

    rsi = compute_rsi(series, rsi_len)
    rsi_smooth = compute_ema(rsi, smooth)
    wilders_p = max(2, rsi_len * 2 - 1)
    delta_r = rsi_smooth.diff().abs().fillna(0.0)
    ma_atr_rsi = compute_ema(delta_r, wilders_p)
    dar = compute_ema(ma_atr_rsi, wilders_p) * factor

    rs_arr = rsi_smooth.to_numpy(dtype=float)
    dar_arr = dar.to_numpy(dtype=float)
    fast_tl = np.full(n, np.nan, dtype=float)
    for i in range(n):
        if not np.isfinite(rs_arr[i]):
            continue
        d_i = dar_arr[i] if np.isfinite(dar_arr[i]) else 0.0
        if i == 0 or not np.isfinite(fast_tl[i - 1]):
            fast_tl[i] = rs_arr[i]
            continue
        new_short = rs_arr[i] + d_i
        new_long = rs_arr[i] - d_i
        prev_tl = fast_tl[i - 1]
        if rs_arr[i - 1] > prev_tl and rs_arr[i] > prev_tl:
            fast_tl[i] = max(prev_tl, new_long)
        elif rs_arr[i - 1] < prev_tl and rs_arr[i] < prev_tl:
            fast_tl[i] = min(prev_tl, new_short)
        elif rs_arr[i] > prev_tl:
            fast_tl[i] = new_long
        else:
            fast_tl[i] = new_short

    fast_tl_s = pd.Series(fast_tl, index=series.index)
    # True QQE histogram: smoothed RSI relative to its ATR-trailed fast trailing line (not redundant rsi - 50)
    qqe_hist = rsi_smooth - fast_tl_s
    qqe_thresh = (qqe_hist.rolling(50, min_periods=10).std(ddof=0) * 0.35).clip(lower=1.5)
    return qqe_hist, fast_tl_s, qqe_thresh


def compute_force_index(df: pd.DataFrame, span: int = 2) -> pd.Series:
    """Alexander Elder Force Index: EMA_span((Close_t - Close_{t-1}) * Volume_t)."""
    raw = df["Close"].diff().fillna(0.0) * df["Volume"].astype(float)
    return compute_ema(raw, span)


def compute_cvd_metrics(df: pd.DataFrame, window: int = 48) -> pd.DataFrame:
    """Rolling Cumulative Volume Delta (CVD) and causal price-CVD absorption divergence."""
    n = len(df)
    has_taker = "taker_buy_base" in df.columns
    if not has_taker or n == 0:
        return pd.DataFrame(
            {
                "cvd_delta": np.zeros(n, dtype=float),
                "cvd_48": np.zeros(n, dtype=float),
                "cvd_pct": np.zeros(n, dtype=float),
                "cvd_div": ["NONE"] * n,
            },
            index=df.index,
        )

    vol = df["Volume"].astype(float)
    v_buy = df["taker_buy_base"].astype(float).clip(lower=0.0)
    v_sell = (vol - v_buy).clip(lower=0.0)
    delta = v_buy - v_sell
    cvd_roll = delta.rolling(max(1, int(window)), min_periods=1).sum()
    # Cumulative anchor CVD removes 48-bar rolling drop-off noise when comparing pivot points
    cvd_cum = delta.cumsum()
    cvd_pct = (delta / vol.replace(0, np.nan)).fillna(0.0).clip(-1.0, 1.0)
    taker3 = (v_buy / vol.replace(0, np.nan) * 100.0).clip(0.0, 100.0).fillna(50.0).rolling(3, min_periods=1).mean()

    lows = df["Low"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    cvd_arr = cvd_roll.to_numpy(dtype=float)
    cvd_cum_arr = cvd_cum.to_numpy(dtype=float)
    t3_arr = taker3.to_numpy(dtype=float)
    div_labels = ["NONE"] * n

    for t in range(23, n):
        prior_start = max(0, t - 22)
        prior_end = max(0, t - 4)  # strictly [t-22 .. t-5]
        if prior_end <= prior_start:
            continue
        win_cvd = cvd_cum_arr[max(0, t - window + 1) : t + 1]
        cvd_std = float(np.std(win_cvd))
        if cvd_std <= 0 or not np.isfinite(cvd_std):
            continue

        prior_low_idx = prior_start + int(np.argmin(lows[prior_start:prior_end]))
        prior_high_idx = prior_start + int(np.argmax(highs[prior_start:prior_end]))
        recent_low = float(np.min(lows[max(0, t - 2) : t + 1]))
        recent_high = float(np.max(highs[max(0, t - 2) : t + 1]))

        bull_div = (
            recent_low < lows[prior_low_idx]
            and cvd_cum_arr[t] > cvd_cum_arr[prior_low_idx] + 0.15 * cvd_std
            and t3_arr[t] >= 50.0
        )
        bear_div = (
            recent_high > highs[prior_high_idx]
            and cvd_cum_arr[t] < cvd_cum_arr[prior_high_idx] - 0.15 * cvd_std
            and t3_arr[t] <= 50.0
        )
        if bull_div and not bear_div:
            div_labels[t] = "BULL"
        elif bear_div and not bull_div:
            div_labels[t] = "BEAR"

    return pd.DataFrame(
        {
            "cvd_delta": delta.values,
            "cvd_48": cvd_arr,
            "cvd_pct": cvd_pct.values,
            "cvd_div": div_labels,
        },
        index=df.index,
    )


def detect_causal_smc(
    df: pd.DataFrame,
    swing_window: int = 3,
    pool_len: int = 20,
) -> pd.DataFrame:
    """Strictly causal Swing Failure Pattern (Turtle Soup / SFP) and closed-3-bar Fair Value Gap (FVG)."""
    n = len(df)
    bull_sfp = np.zeros(n, dtype=bool)
    bear_sfp = np.zeros(n, dtype=bool)
    bull_fvg = np.zeros(n, dtype=bool)
    bear_fvg = np.zeros(n, dtype=bool)
    bull_fvg_lo = np.full(n, np.nan, dtype=float)
    bull_fvg_hi = np.full(n, np.nan, dtype=float)
    bear_fvg_lo = np.full(n, np.nan, dtype=float)
    bear_fvg_hi = np.full(n, np.nan, dtype=float)
    sfp_signal = ["NONE"] * n

    if n < 3:
        return pd.DataFrame(
            {
                "bull_sfp": bull_sfp,
                "bear_sfp": bear_sfp,
                "bull_fvg": bull_fvg,
                "bear_fvg": bear_fvg,
                "sfp_signal": sfp_signal,
                "bull_fvg_low": bull_fvg_lo,
                "bull_fvg_high": bull_fvg_hi,
                "bear_fvg_low": bear_fvg_lo,
                "bear_fvg_high": bear_fvg_hi,
            },
            index=df.index,
        )

    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    atr = (df["atr14"] if "atr14" in df.columns else compute_atr(df, 14)).to_numpy(dtype=float)

    sw = max(2, int(swing_window))
    pl = max(5, int(pool_len))

    for t in range(2, n):
        # Causal 3-bar FVG confirmed at bar t close: [t-2, t-1, t]
        atr_prev = atr[t - 1] if np.isfinite(atr[t - 1]) else closes[t - 1] * 0.008
        if lows[t] > highs[t - 2] and (closes[t - 1] - opens[t - 1]) > 0.8 * atr_prev:
            bull_fvg[t] = True
            bull_fvg_lo[t] = highs[t - 2]
            bull_fvg_hi[t] = lows[t]
        if highs[t] < lows[t - 2] and (opens[t - 1] - closes[t - 1]) > 0.8 * atr_prev:
            bear_fvg[t] = True
            bear_fvg_lo[t] = highs[t]
            bear_fvg_hi[t] = lows[t - 2]

        # Causal SFP / Turtle Soup against strictly prior pool [t - pl - sw + 1 .. t - sw]
        pool_end = t - sw + 1  # exclusive -> ends at t - sw
        if pool_end >= 5:
            pool_start = max(0, pool_end - pl)
            l_pool = float(np.min(lows[pool_start:pool_end]))
            h_pool = float(np.max(highs[pool_start:pool_end]))
            atr_t = atr[t] if np.isfinite(atr[t]) else closes[t] * 0.008
            body = abs(closes[t] - opens[t])
            lower_wick = min(opens[t], closes[t]) - lows[t]
            upper_wick = highs[t] - max(opens[t], closes[t])

            # Prior middle bar(s) [t - sw + 1 .. t - 2] must not have already broken the pool
            mid_start = pool_end
            mid_end = t - 1
            no_prior_low_break = True if mid_end <= mid_start else bool(np.min(lows[mid_start:mid_end]) >= l_pool - 0.05 * atr_t)
            no_prior_high_break = True if mid_end <= mid_start else bool(np.max(highs[mid_start:mid_end]) <= h_pool + 0.05 * atr_t)

            sweep_low = min(lows[t], lows[t - 1])
            sweep_high = max(highs[t], highs[t - 1])

            if (
                no_prior_low_break
                and sweep_low < l_pool - 0.05 * atr_t
                and closes[t] > l_pool
                and (closes[t] > opens[t] or lower_wick >= 1.3 * body)
            ):
                bull_sfp[t] = True

            if (
                no_prior_high_break
                and sweep_high > h_pool + 0.05 * atr_t
                and closes[t] < h_pool
                and (closes[t] < opens[t] or upper_wick >= 1.3 * body)
            ):
                bear_sfp[t] = True

            if bull_sfp[t] and not bear_sfp[t]:
                sfp_signal[t] = "BULL_SFP"
            elif bear_sfp[t] and not bull_sfp[t]:
                sfp_signal[t] = "BEAR_SFP"

    return pd.DataFrame(
        {
            "bull_sfp": bull_sfp,
            "bear_sfp": bear_sfp,
            "bull_fvg": bull_fvg,
            "bear_fvg": bear_fvg,
            "sfp_signal": sfp_signal,
            "bull_fvg_low": bull_fvg_lo,
            "bull_fvg_high": bull_fvg_hi,
            "bear_fvg_low": bear_fvg_lo,
            "bear_fvg_high": bear_fvg_hi,
        },
        index=df.index,
    )


def _classify_regime_row(
    price_1h: float,
    high_1h: float,
    low_1h: float,
    atr_1h: float,
    adx_1h: float,
    plus_di_1h: float,
    minus_di_1h: float,
    ker_1h: float,
    chop_1h: float,
    ema20_1h: float,
    ema50_1h: float,
    kama_1h: float,
    sqz_on_1h: bool,
    bw_pctile_1h: float,
    sqz_on_15m: bool = False,
    range_15m: float = 0.0,
    atr_15m: float = 0.0,
    has_15m: bool = False,
) -> str:
    atr_pct_1h = (atr_1h / max(price_1h, 1e-9)) * 100.0
    if atr_pct_1h >= 4.2:
        return "HIGH_VOL_CHAOS"
    range_15m_pct = (range_15m / max(price_1h, 1e-9)) * 100.0
    if has_15m and atr_15m > 0 and range_15m >= 3.2 * atr_15m and range_15m_pct >= 2.2 and ker_1h < 0.22 and chop_1h > 55.0:
        return "HIGH_VOL_CHAOS"
    range_1h_pct = ((high_1h - low_1h) / max(price_1h, 1e-9)) * 100.0
    if not has_15m and atr_1h > 0 and (high_1h - low_1h) >= 3.2 * atr_1h and range_1h_pct >= 3.0 and ker_1h < 0.22 and chop_1h > 55.0:
        return "HIGH_VOL_CHAOS"

    is_strong_trend_1h = (adx_1h >= 22.0 or (adx_1h >= 18.0 and ker_1h >= 0.32)) and chop_1h < 54.0
    if (sqz_on_15m or sqz_on_1h or (bw_pctile_1h <= 20.0 and chop_1h > 52.0)) and not is_strong_trend_1h:
        return "SQUEEZE_COIL"

    if is_strong_trend_1h:
        bull_struct = (price_1h > ema20_1h > ema50_1h) or (price_1h > kama_1h and price_1h > ema20_1h)
        bear_struct = (price_1h < ema20_1h < ema50_1h) or (price_1h < kama_1h and price_1h < ema20_1h)
        if bull_struct and plus_di_1h > minus_di_1h:
            return "TRENDING_UP"
        if bear_struct and minus_di_1h > plus_di_1h:
            return "TRENDING_DOWN"

    return "RANGING"


def classify_market_regime(edf_1h: pd.DataFrame, edf_15m: pd.DataFrame | None = None) -> str:
    """Deterministic 5-state Market Regime Router: HIGH_VOL_CHAOS | SQUEEZE_COIL | TRENDING_UP | TRENDING_DOWN | RANGING."""
    if edf_1h is None or edf_1h.empty:
        return "RANGING"
    e1h = edf_1h if "ker14" in edf_1h.columns else enrich_dataframe(edf_1h)
    h0 = e1h.iloc[-1]

    has_15m = False
    sqz_on_15m = False
    range_15m = 0.0
    atr_15m = 0.0
    if edf_15m is not None and not edf_15m.empty:
        e15 = edf_15m if "squeeze_on" in edf_15m.columns else enrich_dataframe(edf_15m)
        c0 = e15.iloc[-1]
        has_15m = True
        sqz_on_15m = bool(c0["squeeze_on"]) if pd.notna(c0["squeeze_on"]) else False
        range_15m = float(c0["High"]) - float(c0["Low"])
        atr_15m = float(c0["atr14"]) if pd.notna(c0["atr14"]) else float(c0["Close"]) * 0.008

    price_1h = float(h0["Close"])
    return _classify_regime_row(
        price_1h=price_1h,
        high_1h=float(h0["High"]),
        low_1h=float(h0["Low"]),
        atr_1h=float(h0["atr14"]) if pd.notna(h0["atr14"]) else price_1h * 0.01,
        adx_1h=float(h0["adx14"]) if pd.notna(h0["adx14"]) else 20.0,
        plus_di_1h=float(h0["plus_di"]) if pd.notna(h0["plus_di"]) else 20.0,
        minus_di_1h=float(h0["minus_di"]) if pd.notna(h0["minus_di"]) else 20.0,
        ker_1h=float(h0["ker14"]) if pd.notna(h0["ker14"]) else 0.25,
        chop_1h=float(h0["chop14"]) if pd.notna(h0["chop14"]) else 50.0,
        ema20_1h=float(h0["ema20"]) if pd.notna(h0["ema20"]) else price_1h,
        ema50_1h=float(h0["ema50"]) if pd.notna(h0["ema50"]) else price_1h,
        kama_1h=float(h0["kama"]) if pd.notna(h0["kama"]) else price_1h,
        sqz_on_1h=bool(h0["squeeze_on"]) if pd.notna(h0["squeeze_on"]) else False,
        bw_pctile_1h=float(h0["bb_width_pctile"]) if pd.notna(h0["bb_width_pctile"]) else 50.0,
        sqz_on_15m=sqz_on_15m,
        range_15m=range_15m,
        atr_15m=atr_15m,
        has_15m=has_15m,
    )


def compute_vwap(df: pd.DataFrame, window: int = 24) -> pd.Series:
    """UTC daily-session anchored VWAP when DatetimeIndex is available; rolling fallback otherwise."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].astype(float).replace(0.0, np.nan)
    if isinstance(df.index, pd.DatetimeIndex):
        session_key = (
            df.index.tz_convert("UTC").strftime("%Y-%m-%d")
            if df.index.tz is not None
            else df.index.strftime("%Y-%m-%d")
        )
        pv = (tp * vol).groupby(session_key).cumsum()
        vv = vol.groupby(session_key).cumsum()
        return (pv / vv).ffill().fillna(df["Close"])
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
    atr = compute_atr(df, period).ffill().fillna(df["Close"] * 0.01)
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
    """Attach standard + causal regime/order-flow/adaptive indicator columns onto a copy of OHLCV DataFrame."""
    out = df.copy()
    close = out["Close"]
    out["ema9"] = compute_ema(close, 9)
    out["ema20"] = compute_ema(close, 20)
    out["ema50"] = compute_ema(close, 50)
    out["ema200"] = compute_ema(close, 200)
    out["rsi2"] = compute_rsi(close, 2)
    out["rsi14"] = compute_rsi(close, 14)
    out["mfi14"] = _compute_mfi(out, 14)
    out["macd"], out["macd_signal"], out["macd_hist"] = compute_macd(close)
    out["atr14"] = compute_atr(out, 14)
    out["adx14"], out["plus_di"], out["minus_di"] = compute_adx_di(out, 14)
    out["adx_slope"] = out["adx14"].diff(3).fillna(0.0)
    out["ker14"] = compute_ker(close, 14)
    out["chop14"] = compute_chop(out, 14)
    out["kama"] = compute_kama(close, er_period=10, fast=2, slow=30)
    out["hma60"] = compute_hma(close, 60)
    out["zlema21"] = compute_zlema(close, 21)
    out["zlema55"] = compute_zlema(close, 55)

    out["bb_upper"], out["bb_mid"], out["bb_lower"] = compute_bollinger(close, 20, 2.0)
    out["kc_upper"], out["kc_mid"], out["kc_lower"] = compute_keltner(out, 20, 1.5)
    sqz = compute_squeeze_momentum(out, bb_len=20, bb_mult=2.0, kc_len=20, kc_mult=1.5)
    out["squeeze_on"] = sqz["squeeze_on"]
    out["squeeze_release"] = sqz["squeeze_release"]
    out["sqz_mom"] = sqz["sqz_mom"]
    out["bb_width_pct"] = sqz["bb_width_pct"]
    out["bb_width_pctile"] = sqz["bb_width_pctile"]

    out["vwap"] = compute_vwap(out, 24)
    out["kdj_k"], out["kdj_d"], out["kdj_j"] = compute_kdj(out, 9)
    out["supertrend"], out["supertrend_dir"] = compute_supertrend(out, 10, 3.0)
    out["alphatrend"], out["alphatrend_dir"] = compute_alphatrend(out, period=14, coeff=1.0)
    out["qqe_hist"], out["qqe_tl"], out["qqe_thresh"] = compute_qqe_mod(close, rsi_len=6, smooth=5, factor=3.0)

    out["vol_ma20"] = out["Volume"].rolling(20, min_periods=1).mean()
    out["vol_ratio"] = out["Volume"] / out["vol_ma20"].replace(0, np.nan)
    out["force_index_2"] = compute_force_index(out, span=2)
    out["force_index_13"] = compute_force_index(out, span=13)
    fi_denom = (compute_ema(out["Volume"].astype(float), 20) * out["atr14"]).replace(0, np.nan)
    out["force_index_norm_2"] = (out["force_index_2"] / fi_denom).fillna(0.0)

    if "taker_buy_base" in out.columns:
        out["taker_buy_pct"] = (out["taker_buy_base"] / out["Volume"].replace(0, np.nan) * 100.0).clip(0.0, 100.0).fillna(50.0)
    else:
        out["taker_buy_pct"] = 50.0

    cvd = compute_cvd_metrics(out, window=48)
    out["cvd_delta"] = cvd["cvd_delta"]
    out["cvd_48"] = cvd["cvd_48"]
    out["cvd_pct"] = cvd["cvd_pct"]
    out["cvd_div"] = cvd["cvd_div"]

    smc = detect_causal_smc(out, swing_window=3, pool_len=20)
    out["bull_sfp"] = smc["bull_sfp"]
    out["bear_sfp"] = smc["bear_sfp"]
    out["bull_fvg"] = smc["bull_fvg"]
    out["bear_fvg"] = smc["bear_fvg"]
    out["sfp_signal"] = smc["sfp_signal"]

    # Causal per-bar regime classification
    n = len(out)
    regimes = ["RANGING"] * n
    if n > 0:
        c_arr = out["Close"].to_numpy(dtype=float)
        h_arr = out["High"].to_numpy(dtype=float)
        l_arr = out["Low"].to_numpy(dtype=float)
        atr_arr = out["atr14"].to_numpy(dtype=float)
        adx_arr = out["adx14"].to_numpy(dtype=float)
        pdi_arr = out["plus_di"].to_numpy(dtype=float)
        mdi_arr = out["minus_di"].to_numpy(dtype=float)
        ker_arr = out["ker14"].to_numpy(dtype=float)
        chop_arr = out["chop14"].to_numpy(dtype=float)
        e20_arr = out["ema20"].to_numpy(dtype=float)
        e50_arr = out["ema50"].to_numpy(dtype=float)
        kama_arr = out["kama"].to_numpy(dtype=float)
        sqz_arr = out["squeeze_on"].to_numpy(dtype=bool)
        bwp_arr = out["bb_width_pctile"].to_numpy(dtype=float)
        for i in range(n):
            px = c_arr[i]
            regimes[i] = _classify_regime_row(
                price_1h=px,
                high_1h=h_arr[i],
                low_1h=l_arr[i],
                atr_1h=atr_arr[i] if np.isfinite(atr_arr[i]) else px * 0.01,
                adx_1h=adx_arr[i] if np.isfinite(adx_arr[i]) else 20.0,
                plus_di_1h=pdi_arr[i] if np.isfinite(pdi_arr[i]) else 20.0,
                minus_di_1h=mdi_arr[i] if np.isfinite(mdi_arr[i]) else 20.0,
                ker_1h=ker_arr[i] if np.isfinite(ker_arr[i]) else 0.25,
                chop_1h=chop_arr[i] if np.isfinite(chop_arr[i]) else 50.0,
                ema20_1h=e20_arr[i] if np.isfinite(e20_arr[i]) else px,
                ema50_1h=e50_arr[i] if np.isfinite(e50_arr[i]) else px,
                kama_1h=kama_arr[i] if np.isfinite(kama_arr[i]) else px,
                sqz_on_1h=bool(sqz_arr[i]),
                bw_pctile_1h=bwp_arr[i] if np.isfinite(bwp_arr[i]) else 50.0,
                has_15m=False,
            )
    out["regime"] = regimes
    return out


def detect_support_resistance(df: pd.DataFrame, max_levels: int = 3) -> dict[str, Any]:
    """Identify clustered Support & Resistance zones from causal swing pivots + Volume Profile POC."""
    if len(df) < 15:
        price = float(df["Close"].iloc[-1])
        return {"supports": [round(price * 0.98, 6)], "resistances": [round(price * 1.02, 6)], "poc": round(price, 6)}

    price = float(df["Close"].iloc[-1])
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    vols = df["Volume"].values

    # Confirmed causal swing pivots (only pivots closed >= window bars before current bar)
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

    # Dynamic ATR-scaled cluster tolerance: max(0.004, min(0.015, 0.45 * atr / price))
    atr_val = float(df["atr14"].iloc[-1]) if "atr14" in df.columns else float(compute_atr(df, 14).iloc[-1])
    if np.isfinite(atr_val) and atr_val > 0 and price > 0:
        tolerance = max(0.004, min(0.015, 0.45 * atr_val / price))
    else:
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

    if "bull_sfp" in curr and bool(curr["bull_sfp"]):
        patterns.append("看涨流动性扫荡反转(Bullish SFP)")
    elif "bear_sfp" in curr and bool(curr["bear_sfp"]):
        patterns.append("看跌流动性扫荡反转(Bearish SFP)")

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
    at_dir_cur = int(last["alphatrend_dir"]) if pd.notna(last["alphatrend_dir"]) else 1

    return {
        "timeframe": tf_label,
        "price": _smart_round(price),
        "ema20": _smart_round(ema20),
        "ema50": _smart_round(ema50),
        "ema200": _smart_round(ema200),
        "kama": _smart_round(float(last["kama"]) if pd.notna(last["kama"]) else price),
        "hma60": _smart_round(float(last["hma60"]) if pd.notna(last["hma60"]) else price),
        "ema_alignment": ema_alignment,
        "rsi14": round(float(last["rsi14"]), 1),
        "adx14": round(float(last["adx14"]), 1),
        "plus_di": round(float(last["plus_di"]), 1),
        "minus_di": round(float(last["minus_di"]), 1),
        "adx_slope": round(float(last["adx_slope"]), 2),
        "ker14": round(float(last["ker14"]), 3),
        "chop14": round(float(last["chop14"]), 1),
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
        "bb_width_pctile": round(float(last["bb_width_pctile"]), 1),
        "squeeze_on": bool(last["squeeze_on"]),
        "squeeze_release": bool(last["squeeze_release"]),
        "sqz_mom": round(float(last["sqz_mom"]), 6),
        "vwap": _smart_round(float(last["vwap"]) if pd.notna(last["vwap"]) else price),
        "kdj_k": round(float(last["kdj_k"]) if pd.notna(last["kdj_k"]) else 50.0, 1),
        "kdj_d": round(float(last["kdj_d"]) if pd.notna(last["kdj_d"]) else 50.0, 1),
        "kdj_j": round(float(last["kdj_j"]) if pd.notna(last["kdj_j"]) else 50.0, 1),
        "supertrend_dir": "BULL" if st_dir_cur == 1 else "BEAR",
        "supertrend_flip": st_flip,
        "alphatrend_dir": "BULL" if at_dir_cur == 1 else "BEAR",
        "force_index_2": round(float(last["force_index_2"]), 4),
        "force_index_norm_2": round(float(last["force_index_norm_2"]), 3),
        "cvd_48": round(float(last["cvd_48"]), 2),
        "cvd_div": str(last["cvd_div"]),
        "sfp_signal": str(last["sfp_signal"]),
        "regime": str(last["regime"]),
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
