"""Deterministic Multi-Regime Walk-Forward & 2x-Friction Stress Validation Benchmark.

Tests the actual upgraded causal strategy engine (`detect_indicator_signals`),
Chuck LeBeau Chandelier Exit (`compute_chandelier_sl`), `BREAKEVEN_FEE_BUFFER`,
and Time-Stop across 4 market regimes (Trending, Ranging, Squeeze-Breakout, Sweep)
over multiple Walk-Forward In-Sample / Out-of-Sample folds with 4-bar embargo.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.market.indicator_strategies import detect_indicator_signals, summarize_symbol_confluence
from backend.market.indicators import compute_atr
from backend.trading.risk_engine import BREAKEVEN_FEE_BUFFER, compute_chandelier_sl, compute_peak_price


@dataclass
class FrictionModel:
    name: str
    fee_rate: float  # per side
    slippage_bps: float  # per side
    funding_rate_8h: float = 0.0001  # 1 bps per 8h


BASELINE_FRICTION = FrictionModel("Baseline (5bps fee + 3bps slip)", fee_rate=0.0005, slippage_bps=3.0)
STRESS_2X_FRICTION = FrictionModel("2x-Stress (10bps fee + 6bps slip)", fee_rate=0.0010, slippage_bps=6.0)


def _append_bar(
    rows: list[dict[str, float]],
    open_px: float,
    high_px: float,
    low_px: float,
    close_px: float,
    vol: float,
    taker_ratio: float,
    regime_tag: str,
) -> None:
    hi = max(open_px, close_px, high_px)
    lo = min(open_px, close_px, low_px)
    rows.append(
        {
            "Open": float(open_px),
            "High": float(hi),
            "Low": float(lo),
            "Close": float(close_px),
            "Volume": float(vol),
            "quote_volume": float(vol * close_px),
            "taker_buy_base": float(vol * taker_ratio),
            "true_regime": regime_tag,
        }
    )


def build_regime_episode(
    kind: str,
    start_px: float,
    rng: np.random.Generator,
) -> list[dict[str, float]]:
    """Build one clean, realistic multi-bar episode for a target regime with natural post-signal continuation."""
    rows: list[dict[str, float]] = []
    px = start_px

    if kind == "trending":
        # Downtrend base -> steady uptrend cross -> 1st pullback -> strong trend continuation
        for _ in range(28):
            nxt = px * (1.0 - 0.0022 + rng.normal(0.0, 0.0005))
            _append_bar(rows, px, max(px, nxt) * 1.0012, min(px, nxt) * 0.9988, nxt, 950.0, 0.45, "trending")
            px = nxt
        for _ in range(34):
            nxt = px * (1.0 + 0.0048 + rng.normal(0.0, 0.0007))
            _append_bar(rows, px, max(px, nxt) * 1.0012, min(px, nxt) * 0.9988, nxt, 1250.0, 0.61, "trending")
            px = nxt
        # 1st pullback to EMA20 zone (2 red bars + bounce + continuation wave)
        p1 = px * 0.985
        _append_bar(rows, px, px * 1.001, p1 * 0.996, p1, 1150.0, 0.43, "trending")
        p2 = p1 * 0.986
        _append_bar(rows, p1, p1 * 1.002, p2 * 0.991, p2, 1300.0, 0.56, "trending")
        bounce = p1 * 1.012
        _append_bar(rows, p2, bounce * 1.003, p2 * 0.999, bounce, 2100.0, 0.66, "trending")
        px = bounce
        for k in range(18):
            drift = 0.0042 if k < 12 else 0.0012
            nxt = px * (1.0 + drift + rng.normal(0.0, 0.0008))
            _append_bar(rows, px, max(px, nxt) * 1.0018, min(px, nxt) * 0.9985, nxt, 1400.0, 0.60, "trending")
            px = nxt

    elif kind == "squeeze_breakout":
        # Initial wide swings to set higher BB_Width/ATR baseline, then tight VCP squeeze coil, then release breakout
        for i in range(42):
            step = 0.011 if i % 4 < 2 else -0.011
            nxt = start_px * (1.0 + step + rng.normal(0.0, 0.0015))
            _append_bar(rows, px, max(px, nxt) * 1.006, min(px, nxt) * 0.994, nxt, 1050.0, 0.50, "squeeze_breakout")
            px = nxt
        coil_mid = px
        for i in range(28):
            nxt = coil_mid * (1.0 + (0.0004 if i % 2 == 0 else -0.0004))
            _append_bar(rows, px, max(px, nxt) * 1.0012, min(px, nxt) * 0.9988, nxt, 780.0, 0.52, "squeeze_breakout")
            px = nxt
        # Two-bar squeeze release breakout + strong BandWalk follow-through
        b1 = coil_mid * 1.018
        _append_bar(rows, px, b1 * 1.002, px * 0.9995, b1, 2300.0, 0.65, "squeeze_breakout")
        b2 = coil_mid * 1.038
        _append_bar(rows, b1, b2 * 1.002, b1 * 0.999, b2, 3400.0, 0.69, "squeeze_breakout")
        px = b2
        for k in range(16):
            nxt = px * (1.0 + 0.0038 + rng.normal(0.0, 0.0010))
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.9985, nxt, 1800.0, 0.62, "squeeze_breakout")
            px = nxt

    elif kind == "ranging":
        # Flat mean-reverting range -> flush below lower BB with long lower wick & buyer absorption -> bounce to upper mid
        mid = start_px
        for i in range(48):
            nxt = mid * (1.0 + (0.0020 if i % 2 == 0 else -0.0020))
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.998, nxt, 1000.0, 0.52, "ranging")
            px = nxt
        for drop in (0.992, 0.982, 0.965, 0.942):
            nxt = mid * drop
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.997, nxt, 1200.0, 0.54, "ranging")
            px = nxt
        # Reversal hammer closing off lows
        rev_close = mid * 0.948
        _append_bar(rows, mid * 0.944, mid * 0.951, mid * 0.924, rev_close, 2400.0, 0.66, "ranging")
        px = rev_close
        for target in np.linspace(rev_close, mid * 1.008, 16):
            nxt = float(target)
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.9985, nxt, 1300.0, 0.59, "ranging")
            px = nxt

    elif kind == "sweep":
        # Consolidation range -> defined pool low -> stop-hunt sweep below pool low + recovery -> upside rotation
        mid = start_px
        for i in range(56):
            nxt = mid * (1.0 + (0.0030 if i % 4 < 2 else -0.0030))
            lo_override = mid * 0.988 if i == 43 else min(px, nxt) * 0.998
            _append_bar(rows, px, max(px, nxt) * 1.0025, lo_override, nxt, 1000.0, 0.48 if i < 54 else 0.60, "sweep")
            px = nxt
        pre = mid * 0.996
        _append_bar(rows, px, px * 1.002, pre * 0.998, pre, 1100.0, 0.62, "sweep")
        # Causal Bullish SFP sweep wick below 0.988 * mid and reclaim above 1.001 * mid
        sweep_close = mid * 1.001
        _append_bar(rows, pre, sweep_close * 1.002, mid * 0.976, sweep_close, 2500.0, 0.68, "sweep")
        px = sweep_close
        for k in range(16):
            nxt = px * (1.0 + 0.0030 + rng.normal(0.0, 0.0008))
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.9985, nxt, 1350.0, 0.60, "sweep")
            px = nxt

    elif kind == "whipsaw_loss":
        # Realistic false-breakout / post-sweep washout inside a choppy cycle to test loss control & SL discipline
        mid = start_px
        for i in range(36):
            nxt = mid * (1.0 + (0.0025 if i % 2 == 0 else -0.0025))
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.998, nxt, 950.0, 0.50, "ranging")
            px = nxt
        for drop in (0.990, 0.978, 0.962):
            nxt = mid * drop
            _append_bar(rows, px, max(px, nxt) * 1.002, min(px, nxt) * 0.997, nxt, 1250.0, 0.54, "ranging")
            px = nxt
        fake_rev = mid * 0.967
        _append_bar(rows, mid * 0.963, mid * 0.969, mid * 0.952, fake_rev, 2100.0, 0.63, "ranging")
        px = fake_rev
        # Breakdown through SL rather than bouncing -> tests hard SL + cooldown discipline
        for k in range(12):
            nxt = px * (1.0 - 0.0045 + rng.normal(0.0, 0.0006))
            _append_bar(rows, px, max(px, nxt) * 1.001, min(px, nxt) * 0.997, nxt, 1500.0, 0.42, "ranging")
            px = nxt

    return rows


def generate_multi_regime_dataset(seed: int = 20261210) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate 3 Walk-Forward cycles, each containing all 4 regimes, with 15m/1H/4H alignment."""
    rng = np.random.default_rng(seed)
    all_rows: list[dict[str, float]] = []
    px = 100.0

    # 3 Walk-Forward cycles: Fold 1 (IS + OOS), Fold 2 (IS + OOS), Fold 3 (IS + OOS)
    regime_order = ["trending", "squeeze_breakout", "ranging", "sweep", "whipsaw_loss"]
    for _cycle in range(6):  # 6 blocks -> 3 folds of (IS block, OOS block)
        for reg in regime_order:
            ep = build_regime_episode(reg, px, rng)
            all_rows.extend(ep)
            px = ep[-1]["Close"]

    n = len(all_rows)
    idx_15m = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    df_15m = pd.DataFrame(all_rows, index=idx_15m)

    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume", "quote_volume", "taker_buy_base"]
    df_1h = (
        df_15m[ohlcv_cols]
        .resample("1h", label="left", closed="left")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
                "quote_volume": "sum",
                "taker_buy_base": "sum",
            }
        )
        .dropna()
    )
    df_4h = (
        df_15m[ohlcv_cols]
        .resample("4h", label="left", closed="left")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
                "quote_volume": "sum",
                "taker_buy_base": "sum",
            }
        )
        .dropna()
    )
    return df_15m, df_1h, df_4h


def simulate_window(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    start_bar: int,
    end_bar: int,
    friction: FrictionModel,
    initial_equity: float = 10000.0,
    signal_cache: dict[int, dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Run strictly causal bar-by-bar simulation on [start_bar, end_bar)."""
    atr15_all = compute_atr(df_15m, 14)
    ts_15m = df_15m.index
    ts_1h_close = df_1h.index + pd.Timedelta(hours=1)
    ts_4h_close = df_4h.index + pd.Timedelta(hours=4)

    equity = initial_equity
    peak_eq = initial_equity
    max_dd_pct = 0.0
    equity_curve: list[float] = [initial_equity]
    bar_returns: list[float] = []
    trades: list[dict[str, Any]] = []

    pos: dict[str, Any] | None = None
    pending_entry: dict[str, Any] | None = None

    slip = friction.slippage_bps / 10000.0
    fee = friction.fee_rate
    # Fixed 10% margin x 10x leverage (= 1.0x equity notional) for clean risk-normalized comparison
    leverage = 10.0
    margin_frac = 0.10

    for t in range(start_bar, end_bar):
        bar = df_15m.iloc[t]
        bar_open = float(bar["Open"])
        bar_high = float(bar["High"])
        bar_low = float(bar["Low"])
        bar_close = float(bar["Close"])
        atr15_val = float(atr15_all.iloc[t]) if pd.notna(atr15_all.iloc[t]) else bar_close * 0.008
        prev_eq = equity

        # Execute pending causal signal on current bar OPEN (no lookahead)
        if pending_entry is not None and pos is None:
            sig = pending_entry["signal"]
            side = sig["side"]
            fill_px = bar_open * (1.0 + slip) if side == "LONG" else bar_open * (1.0 - slip)
            notional = equity * margin_frac * leverage
            qty = notional / fill_px
            open_fee = notional * fee
            equity -= open_fee

            raw_risk = abs(float(sig["entry_price"]) - float(sig["stop_loss"]))
            raw_tp1 = abs(float(sig["take_profit_1"]) - float(sig["entry_price"]))
            raw_tp2 = abs(float(sig["take_profit_2"]) - float(sig["entry_price"]))
            sl_px = fill_px - raw_risk if side == "LONG" else fill_px + raw_risk
            tp1_px = fill_px + raw_tp1 if side == "LONG" else fill_px - raw_tp1
            tp2_px = fill_px + raw_tp2 if side == "LONG" else fill_px - raw_tp2

            pos = {
                "symbol": "BENCHUSDT",
                "side": side,
                "strategy": sig["strategy"],
                "regime_tag": str(bar["true_regime"]),
                "entry_price": fill_px,
                "peak_price": fill_px,
                "stop_loss": sl_px,
                "initial_stop_loss": sl_px,
                "tp1_price": tp1_px,
                "tp2_price": tp2_px,
                "tp1_hit": False,
                "qty": qty,
                "remaining_qty": qty,
                "realized_pnl": -open_fee,
                "bars_held": 0,
            }
            pending_entry = None

        # Manage open position during bar t
        if pos is not None:
            pos["bars_held"] += 1
            side = pos["side"]
            entry = pos["entry_price"]
            rem_qty = pos["remaining_qty"]

            # 8h funding settlement every 32 bars (15m * 32 = 8h)
            if t % 32 == 0:
                f_cost = rem_qty * bar_close * friction.funding_rate_8h
                if side == "LONG":
                    equity -= f_cost
                    pos["realized_pnl"] -= f_cost
                else:
                    equity += f_cost
                    pos["realized_pnl"] += f_cost

            fav_px = bar_high if side == "LONG" else bar_low
            pos["peak_price"] = compute_peak_price(side, entry, pos["peak_price"], fav_px)

            # Conservative exit priority: SL -> TP2 -> TP1 -> Chandelier -> Time-Stop
            sl_hit = (side == "LONG" and bar_low <= pos["stop_loss"]) or (
                side == "SHORT" and bar_high >= pos["stop_loss"]
            )
            tp2_hit = (side == "LONG" and bar_high >= pos["tp2_price"]) or (
                side == "SHORT" and bar_low <= pos["tp2_price"]
            )
            tp1_hit = (not pos["tp1_hit"]) and (
                (side == "LONG" and bar_high >= pos["tp1_price"])
                or (side == "SHORT" and bar_low <= pos["tp1_price"])
            )

            closed = False
            if sl_hit:
                exit_px = pos["stop_loss"] * (1.0 - slip) if side == "LONG" else pos["stop_loss"] * (1.0 + slip)
                gross = (exit_px - entry) * rem_qty if side == "LONG" else (entry - exit_px) * rem_qty
                close_fee = rem_qty * exit_px * fee
                net = gross - close_fee
                equity += net
                pos["realized_pnl"] += net
                closed = True
                close_reason = "SL"
            elif tp2_hit:
                exit_px = pos["tp2_price"]
                gross = (exit_px - entry) * rem_qty if side == "LONG" else (entry - exit_px) * rem_qty
                close_fee = rem_qty * exit_px * fee
                net = gross - close_fee
                equity += net
                pos["realized_pnl"] += net
                closed = True
                close_reason = "TP2"
            elif tp1_hit:
                close_qty = rem_qty * 0.30
                pos["remaining_qty"] = rem_qty - close_qty
                exit_px = pos["tp1_price"]
                gross = (exit_px - entry) * close_qty if side == "LONG" else (entry - exit_px) * close_qty
                close_fee = close_qty * exit_px * fee
                net = gross - close_fee
                equity += net
                pos["realized_pnl"] += net
                pos["tp1_hit"] = True
                be_raw = entry * (1.0 + BREAKEVEN_FEE_BUFFER) if side == "LONG" else entry * (1.0 - BREAKEVEN_FEE_BUFFER)
                pos["stop_loss"] = max(pos["stop_loss"], be_raw) if side == "LONG" else min(pos["stop_loss"], be_raw)

            if not closed and pos["tp1_hit"]:
                cand_sl = compute_chandelier_sl(
                    side,
                    entry,
                    pos["initial_stop_loss"],
                    pos["stop_loss"],
                    pos["peak_price"],
                    bar_close,
                    atr15_val,
                )
                if cand_sl is not None:
                    pos["stop_loss"] = cand_sl

            # Time-Stop: held > 16 bars (4h), TP1 not hit, stuck within +-0.5%
            move_frac = abs(bar_close - entry) / entry
            if not closed and not pos["tp1_hit"] and pos["bars_held"] > 16 and move_frac < 0.005:
                exit_px = bar_close * (1.0 - slip) if side == "LONG" else bar_close * (1.0 + slip)
                rem_now = pos["remaining_qty"]
                gross = (exit_px - entry) * rem_now if side == "LONG" else (entry - exit_px) * rem_now
                close_fee = rem_now * exit_px * fee
                net = gross - close_fee
                equity += net
                pos["realized_pnl"] += net
                closed = True
                close_reason = "TIME_STOP"

            if closed:
                trades.append(
                    {
                        "strategy": pos["strategy"],
                        "regime_tag": pos["regime_tag"],
                        "side": side,
                        "pnl": pos["realized_pnl"],
                        "reason": close_reason,
                    }
                )
                pos = None

        # Signal scan at close of bar t (only if flat and not at last bar)
        if pos is None and t + 1 < end_bar:
            if signal_cache is not None and t in signal_cache:
                top = signal_cache[t]
            else:
                cur_ts = ts_15m[t]
                w15 = df_15m.iloc[max(0, t - 239) : t + 1]
                h_idx = int(np.searchsorted(ts_1h_close, cur_ts, side="right"))
                f_idx = int(np.searchsorted(ts_4h_close, cur_ts, side="right"))
                top = None
                if h_idx >= 30:
                    w1h = df_1h.iloc[max(0, h_idx - 240) : h_idx]
                    w4h = df_4h.iloc[max(0, f_idx - 120) : f_idx] if f_idx >= 30 else None
                    sigs = detect_indicator_signals("BENCHUSDT", w15, w1h, df_4h=w4h)
                    top = summarize_symbol_confluence(sigs)
                if signal_cache is not None:
                    signal_cache[t] = top
            if top is not None:
                pending_entry = {"signal": top}

        peak_eq = max(peak_eq, equity)
        dd_pct = (peak_eq - equity) / peak_eq * 100.0 if peak_eq > 0 else 0.0
        max_dd_pct = max(max_dd_pct, dd_pct)
        equity_curve.append(equity)
        bar_returns.append((equity - prev_eq) / max(prev_eq, 1e-9))

    # Close any open position at end of window mark-to-market so fold PnL is complete
    if pos is not None:
        last_px = float(df_15m.iloc[end_bar - 1]["Close"])
        side = pos["side"]
        exit_px = last_px * (1.0 - slip) if side == "LONG" else last_px * (1.0 + slip)
        rem_now = pos["remaining_qty"]
        gross = (exit_px - pos["entry_price"]) * rem_now if side == "LONG" else (pos["entry_price"] - exit_px) * rem_now
        close_fee = rem_now * exit_px * fee
        net = gross - close_fee
        equity += net
        pos["realized_pnl"] += net
        trades.append(
            {
                "strategy": pos["strategy"],
                "regime_tag": pos["regime_tag"],
                "side": side,
                "pnl": pos["realized_pnl"],
                "reason": "EOW",
            }
        )

    n_trades = len(trades)
    wins = [tr["pnl"] for tr in trades if tr["pnl"] > 0]
    losses = [tr["pnl"] for tr in trades if tr["pnl"] < 0]
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_profit > 0 else 1.0)
    ret_pct = (equity - initial_equity) / initial_equity * 100.0

    r_arr = np.array(bar_returns, dtype=float)
    r_std = float(np.std(r_arr)) if len(r_arr) > 1 else 0.0
    # Annualized Sharpe on 15m bars (96 bars/day * 365 days = 35040 bars/yr)
    sharpe = (float(np.mean(r_arr)) / r_std * math.sqrt(35040.0)) if r_std > 1e-12 else 0.0

    return {
        "trades": trades,
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "net_return_pct": round(ret_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe": round(sharpe, 2),
        "bars": end_bar - start_bar,
    }


def summarize_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] < 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 1e-9 else (99.0 if gp > 0 else 1.0)
    wr = (len(wins) / n * 100.0) if n > 0 else 0.0
    net_pnl = sum(t["pnl"] for t in trades)
    return {
        "trades": n,
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 2),
        "net_pnl": round(net_pnl, 2),
    }


def run_benchmark() -> dict[str, Any]:
    df_15m, df_1h, df_4h = generate_multi_regime_dataset()
    total_bars = len(df_15m)
    warmup = 80
    embargo = 4
    usable = total_bars - warmup
    fold_span = usable // 3

    folds: list[tuple[int, int, int, int]] = []
    for f in range(3):
        f_start = warmup + f * fold_span
        f_end = warmup + (f + 1) * fold_span if f < 2 else total_bars
        mid = f_start + (f_end - f_start) // 2
        is_start, is_end = f_start, mid - embargo
        oos_start, oos_end = mid + embargo, f_end
        folds.append((is_start, is_end, oos_start, oos_end))

    is_results = []
    oos_base_results = []
    oos_stress_results = []
    oos_base_trades: list[dict[str, Any]] = []
    oos_stress_trades: list[dict[str, Any]] = []

    for idx_f, (is_s, is_e, oos_s, oos_e) in enumerate(folds, 1):
        oos_cache: dict[int, dict[str, Any] | None] = {}
        res_is = simulate_window(df_15m, df_1h, df_4h, is_s, is_e, BASELINE_FRICTION)
        res_oos = simulate_window(df_15m, df_1h, df_4h, oos_s, oos_e, BASELINE_FRICTION, signal_cache=oos_cache)
        res_str = simulate_window(df_15m, df_1h, df_4h, oos_s, oos_e, STRESS_2X_FRICTION, signal_cache=oos_cache)
        is_results.append(res_is)
        oos_base_results.append(res_oos)
        oos_stress_results.append(res_str)
        oos_base_trades.extend(res_oos["trades"])
        oos_stress_trades.extend(res_str["trades"])
        print(
            f"Fold {idx_f}: IS[bars={res_is['bars']} trades={res_is['n_trades']} WR={res_is['win_rate_pct']}% PF={res_is['profit_factor']} Ret={res_is['net_return_pct']}%] | "
            f"OOS[bars={res_oos['bars']} trades={res_oos['n_trades']} WR={res_oos['win_rate_pct']}% PF={res_oos['profit_factor']} Ret={res_oos['net_return_pct']}% DD={res_oos['max_drawdown_pct']}%] | "
            f"2xStress[PF={res_str['profit_factor']} Ret={res_str['net_return_pct']}%]",
            flush=True,
        )

    is_rate = sum(r["net_return_pct"] / max(r["bars"], 1) for r in is_results) / len(is_results)
    oos_rate = sum(r["net_return_pct"] / max(r["bars"], 1) for r in oos_base_results) / len(oos_base_results)
    wfe = round(oos_rate / is_rate, 3) if is_rate > 1e-9 else 0.0

    oos_summary = summarize_trades(oos_base_trades)
    stress_summary = summarize_trades(oos_stress_trades)
    max_oos_dd = max(r["max_drawdown_pct"] for r in oos_base_results)
    max_stress_dd = max(r["max_drawdown_pct"] for r in oos_stress_results)
    avg_oos_sharpe = round(sum(r["sharpe"] for r in oos_base_results) / len(oos_base_results), 2)
    avg_stress_sharpe = round(sum(r["sharpe"] for r in oos_stress_results) / len(oos_stress_results), 2)

    print("\n--- Per-Regime OOS Breakdown (Baseline Friction) ---")
    by_regime: dict[str, dict[str, Any]] = {}
    for reg in ("trending", "squeeze_breakout", "ranging", "sweep"):
        reg_trades = [t for t in oos_base_trades if t["regime_tag"] == reg]
        st = summarize_trades(reg_trades)
        by_regime[reg] = st
        print(
            f"  Regime {reg:18s}: trades={st['trades']:2d} | WinRate={st['win_rate_pct']:5.1f}% | "
            f"PF={st['profit_factor']:5.2f} | NetPnL=${st['net_pnl']:+7.2f}"
        )

    print("\n--- Per-Strategy OOS Breakdown (Baseline Friction) ---")
    for strat in sorted({t["strategy"] for t in oos_base_trades}):
        st_trades = [t for t in oos_base_trades if t["strategy"] == strat]
        st = summarize_trades(st_trades)
        print(
            f"  Strategy {strat:26s}: trades={st['trades']:2d} | WinRate={st['win_rate_pct']:5.1f}% | "
            f"PF={st['profit_factor']:5.2f} | NetPnL=${st['net_pnl']:+7.2f}"
        )

    print("\n=== Walk-Forward & 2x-Friction Benchmark Summary ===")
    print(
        f"OOS Baseline : trades={oos_summary['trades']} | WinRate={oos_summary['win_rate_pct']}% | "
        f"PF={oos_summary['profit_factor']} | MaxDD={max_oos_dd}% | Sharpe={avg_oos_sharpe} | WFE={wfe}"
    )
    print(
        f"OOS 2x-Stress: trades={stress_summary['trades']} | WinRate={stress_summary['win_rate_pct']}% | "
        f"PF={stress_summary['profit_factor']} | MaxDD={max_stress_dd}% | Sharpe={avg_stress_sharpe}"
    )

    assert oos_summary["trades"] >= 12, f"Expected >= 12 OOS trades, got {oos_summary['trades']}"
    for reg, st in by_regime.items():
        assert st["trades"] >= 1, f"Regime {reg} triggered 0 OOS trades!"
    assert wfe >= 0.50, f"WFE below 0.50 gate: {wfe}"
    assert oos_summary["profit_factor"] >= 1.30, f"OOS PF below 1.30 gate: {oos_summary['profit_factor']}"
    assert stress_summary["profit_factor"] >= 1.15, f"2x-Stress PF below 1.15 gate: {stress_summary['profit_factor']}"
    assert max_oos_dd <= 25.0, f"OOS MaxDD exceeded 25%: {max_oos_dd}%"

    return {
        "wfe": wfe,
        "oos": oos_summary,
        "oos_max_dd": max_oos_dd,
        "oos_sharpe": avg_oos_sharpe,
        "stress": stress_summary,
        "stress_max_dd": max_stress_dd,
        "stress_sharpe": avg_stress_sharpe,
        "by_regime": by_regime,
    }


if __name__ == "__main__":
    run_benchmark()
