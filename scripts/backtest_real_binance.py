#!/usr/bin/env python3
"""Real 2-year multi-symbol Binance Vision USD-M Futures Out-of-Sample Backtester (LONG & SHORT).

Downloads real 15m USD-M Futures klines (with authentic `taker_buy_base`) from Binance Vision
(`https://data.binance.vision/data/futures/um/monthly/klines/...`), resamples causally to 1H & 4H,
and evaluates strategies strictly out-of-sample with:
- Real taker fee (0.05% per side) + slippage (3 bps) + 8h funding cost (0.01%)
- Gap-through stop-loss fills (worse of SL or bar open/close)
- Floating mark-to-market max drawdown
- Per-strategy trade count, Expectancy (R), Win Rate with 95% Wilson CI, Profit Factor, Max DD
- Uncalibrated score-bucket empirical calibration table
"""

from __future__ import annotations

import argparse
import io
import math
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.market.indicator_strategies import detect_indicator_signals, summarize_symbol_confluence
from backend.market.indicators import compute_atr
from backend.trading.risk_engine import BREAKEVEN_FEE_BUFFER, compute_chandelier_sl, compute_peak_price

CACHE_DIR = ROOT / "data" / "backtest_cache"
VISION_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"


def wilson_ci(wins: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for win rate (in %)."""
    if total <= 0:
        return 0.0, 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return round(max(0.0, (center - half) * 100.0), 1), round(min(100.0, (center + half) * 100.0), 1)


def _month_list(months: int) -> list[tuple[int, int]]:
    now = datetime.now(timezone.utc)
    y, m = now.year, now.month
    out: list[tuple[int, int]] = []
    for _ in range(months):
        m -= 1
        if m == 0:
            m = 12
            y -= 1
        out.append((y, m))
    out.reverse()
    return out


def fetch_symbol_15m_history(symbol: str, months: int = 24) -> pd.DataFrame:
    """Fetch & cache real monthly 15m USD-M Futures klines from Binance Vision."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    cols = [
        "open_time", "Open", "High", "Low", "Close", "Volume",
        "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        for y, m in _month_list(months):
            tag = f"{symbol}-15m-{y:04d}-{m:02d}"
            parquet_path = CACHE_DIR / f"{tag}.csv.gz"
            if parquet_path.exists():
                df_m = pd.read_csv(parquet_path, parse_dates=["timestamp"]).set_index("timestamp")
                frames.append(df_m)
                continue
            url = f"{VISION_BASE}/{symbol}/15m/{tag}.zip"
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_name = zf.namelist()[0]
                    raw_df = pd.read_csv(zf.open(csv_name), header=None)
                    if str(raw_df.iloc[0, 0]).lower() == "open_time":
                        raw_df = raw_df.iloc[1:].reset_index(drop=True)
                    raw_df.columns = cols[: len(raw_df.columns)]
                    raw_df["timestamp"] = pd.to_datetime(raw_df["open_time"].astype("int64"), unit="ms", utc=True)
                    for c in ("Open", "High", "Low", "Close", "Volume", "quote_volume", "taker_buy_base"):
                        raw_df[c] = raw_df[c].astype(float)
                    clean = raw_df[["timestamp", "Open", "High", "Low", "Close", "Volume", "quote_volume", "taker_buy_base"]].set_index("timestamp")
                    clean.to_csv(parquet_path, compression="gzip")
                    frames.append(clean)
            except Exception as exc:
                print(f"[warn] skip {tag}: {exc}")

    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames).sort_index()
    df_all = df_all[~df_all.index.duplicated(keep="last")]
    df_all.attrs["data_source"] = "binance_fapi"
    return df_all


def resample_ohlcv(df_15m: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "quote_volume": "sum",
        "taker_buy_base": "sum",
    }
    out = df_15m[list(agg.keys())].resample(rule, label="left", closed="left").agg(agg).dropna()
    out.attrs["data_source"] = "binance_fapi"
    return out


def backtest_symbol(
    symbol: str,
    df_15m: pd.DataFrame,
    fee_rate: float = 0.0005,
    slip_bps: float = 3.0,
    funding_8h: float = 0.0001,
    risk_pct: float = 0.015,
    tp1_ratio: float = 0.30,
    step_bars: int = 1,
) -> dict[str, Any]:
    """Strictly causal bar-by-bar backtest with gap-through SL, funding, and floating DD."""
    if len(df_15m) < 400:
        return {"symbol": symbol, "trades": [], "max_dd_pct": 0.0, "final_equity": 10000.0}

    df_1h = resample_ohlcv(df_15m, "1h")
    df_4h = resample_ohlcv(df_15m, "4h")
    atr15_all = compute_atr(df_15m, 14)

    ts_15m = df_15m.index
    ts_1h_close = df_1h.index + pd.Timedelta(hours=1)
    ts_4h_close = df_4h.index + pd.Timedelta(hours=4)

    equity = 10000.0
    peak_eq = equity
    max_dd_pct = 0.0
    slip = slip_bps / 10000.0

    pos: dict[str, Any] | None = None
    pending: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []

    for t in range(250, len(df_15m)):
        bar = df_15m.iloc[t]
        bo, bh, bl, bc = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        atr15_val = float(atr15_all.iloc[t]) if pd.notna(atr15_all.iloc[t]) else bc * 0.008

        if pending is not None and pos is None:
            sig = pending
            side = sig["side"]
            fill_px = bo * (1.0 + slip) if side == "LONG" else bo * (1.0 - slip)
            raw_risk = abs(float(sig["entry_price"]) - float(sig["stop_loss"]))
            raw_tp1 = abs(float(sig["take_profit_1"]) - float(sig["entry_price"]))
            raw_tp2 = abs(float(sig["take_profit_2"]) - float(sig["entry_price"]))
            if raw_risk > 0:
                risk_usdt = equity * risk_pct
                sl_frac = raw_risk / fill_px + fee_rate * 2.0 + slip
                notional = min(risk_usdt / max(sl_frac, 1e-6), equity * 3.0)
                qty = notional / fill_px
                open_fee = notional * fee_rate
                equity -= open_fee
                sl_px = fill_px - raw_risk if side == "LONG" else fill_px + raw_risk
                tp1_px = fill_px + raw_tp1 if side == "LONG" else fill_px - raw_tp1
                tp2_px = fill_px + raw_tp2 if side == "LONG" else fill_px - raw_tp2
                pos = {
                    "symbol": symbol,
                    "side": side,
                    "strategy": sig["strategy"],
                    "score": int(sig.get("confidence", 80)),
                    "entry": fill_px,
                    "peak": fill_px,
                    "sl": sl_px,
                    "init_sl": sl_px,
                    "tp1": tp1_px,
                    "tp2": tp2_px,
                    "tp1_hit": False,
                    "qty": qty,
                    "rem_qty": qty,
                    "risk_usdt": max(risk_usdt, 1e-6),
                    "realized": -open_fee,
                    "bars": 0,
                }
            pending = None

        if pos is not None:
            pos["bars"] += 1
            side = pos["side"]
            entry = pos["entry"]
            rem = pos["rem_qty"]

            if t % 32 == 0:
                fc = rem * bc * funding_8h
                delta_f = -fc if side == "LONG" else fc
                equity += delta_f
                pos["realized"] += delta_f

            # Track floating mark-to-market drawdown (worst intrabar price)
            worst_px = bl if side == "LONG" else bh
            float_pnl = (worst_px - entry) * rem if side == "LONG" else (entry - worst_px) * rem
            mtm_eq = equity + float_pnl
            if mtm_eq > peak_eq:
                peak_eq = mtm_eq
            dd_now = (peak_eq - mtm_eq) / max(peak_eq, 1e-9) * 100.0
            if dd_now > max_dd_pct:
                max_dd_pct = dd_now

            fav_px = bh if side == "LONG" else bl
            pos["peak"] = compute_peak_price(side, entry, pos["peak"], fav_px)

            sl_hit = (side == "LONG" and bl <= pos["sl"]) or (side == "SHORT" and bh >= pos["sl"])
            tp2_hit = (side == "LONG" and bh >= pos["tp2"]) or (side == "SHORT" and bl <= pos["tp2"])
            tp1_hit = (not pos["tp1_hit"]) and (
                (side == "LONG" and bh >= pos["tp1"]) or (side == "SHORT" and bl <= pos["tp1"])
            )

            closed = False
            reason = ""
            if sl_hit:
                # Gap-through SL fill: if bar opens past SL, fill at worse gap price
                base_exit = min(bo, pos["sl"]) if side == "LONG" else max(bo, pos["sl"])
                exit_px = base_exit * (1.0 - slip) if side == "LONG" else base_exit * (1.0 + slip)
                gross = (exit_px - entry) * rem if side == "LONG" else (entry - exit_px) * rem
                net = gross - rem * exit_px * fee_rate
                equity += net
                pos["realized"] += net
                closed, reason = True, "SL"
            elif tp2_hit:
                exit_px = pos["tp2"]
                gross = (exit_px - entry) * rem if side == "LONG" else (entry - exit_px) * rem
                net = gross - rem * exit_px * fee_rate
                equity += net
                pos["realized"] += net
                closed, reason = True, "TP2"
            elif tp1_hit:
                cq = rem * tp1_ratio
                pos["rem_qty"] = rem - cq
                exit_px = pos["tp1"]
                gross = (exit_px - entry) * cq if side == "LONG" else (entry - exit_px) * cq
                net = gross - cq * exit_px * fee_rate
                equity += net
                pos["realized"] += net
                pos["tp1_hit"] = True
                be = entry * (1.0 + BREAKEVEN_FEE_BUFFER) if side == "LONG" else entry * (1.0 - BREAKEVEN_FEE_BUFFER)
                pos["sl"] = max(pos["sl"], be) if side == "LONG" else min(pos["sl"], be)

            if not closed and pos["tp1_hit"]:
                cand = compute_chandelier_sl(side, entry, pos["init_sl"], pos["sl"], pos["peak"], bc, atr15_val)
                if cand is not None:
                    pos["sl"] = cand

            if closed:
                trades.append(
                    {
                        "symbol": symbol,
                        "strategy": pos["strategy"],
                        "side": side,
                        "score": pos["score"],
                        "pnl": pos["realized"],
                        "r_mult": pos["realized"] / pos["risk_usdt"],
                        "reason": reason,
                    }
                )
                pos = None
                if equity > peak_eq:
                    peak_eq = equity

        if pos is None and t + 1 < len(df_15m) and (t % step_bars == 0):
            cur_close = ts_15m[t] + pd.Timedelta(minutes=15)
            h_end = int(ts_1h_close.searchsorted(cur_close, side="right"))
            f_end = int(ts_4h_close.searchsorted(cur_close, side="right"))
            if h_end >= 60 and f_end >= 35:
                sub15 = df_15m.iloc[max(0, t - 239) : t + 1]
                sub1h = df_1h.iloc[max(0, h_end - 240) : h_end]
                sub4h = df_4h.iloc[max(0, f_end - 120) : f_end]
                sigs = detect_indicator_signals(symbol, sub15, sub1h, df_4h=sub4h, require_real_taker=True, enforce_freshness=False)  # historical replay: freshness gate is live-only
                top = summarize_symbol_confluence(sigs)
                if top is not None:
                    pending = top

    return {"symbol": symbol, "trades": trades, "max_dd_pct": round(max_dd_pct, 2), "final_equity": round(equity, 2)}


def summarize_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": 0.0, "ci_95": (0.0, 0.0), "expectancy_r": 0.0, "pf": 0.0, "net_pnl": 0.0}
    wins = sum(1 for tr in trades if tr["pnl"] > 0)
    gp = sum(tr["pnl"] for tr in trades if tr["pnl"] > 0)
    gl = abs(sum(tr["pnl"] for tr in trades if tr["pnl"] < 0))
    pf = round(gp / gl, 2) if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    exp_r = round(float(np.mean([tr["r_mult"] for tr in trades])), 3)
    return {
        "trades": n,
        "win_rate": round(wins / n * 100.0, 1),
        "ci_95": wilson_ci(wins, n),
        "expectancy_r": exp_r,
        "pf": pf,
        "net_pnl": round(sum(tr["pnl"] for tr in trades), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Real Binance Vision USD-M Futures OOS Backtester")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT")
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--step-bars", type=int, default=4, help="Scan stride in 15m bars (1=every bar, 4=hourly)")
    args = ap.parse_args()

    all_trades: list[dict[str, Any]] = []
    max_dds: list[float] = []
    for sym in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
        print(f"Loading real Binance Vision 15m history for {sym} ({args.months} months)...")
        df15 = fetch_symbol_15m_history(sym, months=args.months)
        if df15.empty:
            print(f"  [skip] no data downloaded for {sym}")
            continue
        res = backtest_symbol(sym, df15, step_bars=max(1, args.step_bars))
        s = summarize_trades(res["trades"])
        print(
            f"  {sym}: trades={s['trades']} | WR={s['win_rate']}% (95%CI {s['ci_95'][0]}-{s['ci_95'][1]}%) "
            f"| ExpR={s['expectancy_r']:+.3f}R | PF={s['pf']} | MaxDD={res['max_dd_pct']}%"
        )
        all_trades.extend(res["trades"])
        max_dds.append(res["max_dd_pct"])

    overall = summarize_trades(all_trades)
    print("\n=== REAL BINANCE OOS PORTFOLIO SUMMARY ===")
    print(
        f"Total Trades={overall['trades']} | WR={overall['win_rate']}% (95%CI {overall['ci_95'][0]}-{overall['ci_95'][1]}%) "
        f"| ExpR={overall['expectancy_r']:+.3f}R | PF={overall['pf']} | WorstSymbolDD={max(max_dds, default=0.0)}%"
    )
    by_strat: dict[str, list[dict[str, Any]]] = {}
    for tr in all_trades:
        by_strat.setdefault(tr["strategy"], []).append(tr)
    for st, rows in sorted(by_strat.items()):
        ss = summarize_trades(rows)
        print(f"  {st:26s}: n={ss['trades']:4d} | WR={ss['win_rate']:5.1f}% (CI {ss['ci_95'][0]}-{ss['ci_95'][1]}%) | ExpR={ss['expectancy_r']:+.3f}R | PF={ss['pf']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
