"""Shared-wallet indicator replay and paired evaluation of recorded AI reviews.

Signals use completed bars, entries use the next open. With --journal compare
identical candidate sets with/without the recorded chief's directional approval.
No trading APIs. This cannot reconstruct historical LLM outputs or order books.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing production config initializes a settings file. Isolate CLI runs.
if __name__ == "__main__":
    import os
    import tempfile
    isolated = tempfile.TemporaryDirectory()
    os.environ["BAQ_DATA_DIR"] = isolated.name

from backend.config import AppSettings
from backend.market.indicator_strategies import detect_indicator_signals, summarize_symbol_confluence
from backend.market.indicators import compute_atr
from backend.trading.risk_engine import RiskEngine, BREAKEVEN_FEE_BUFFER, compute_chandelier_sl
from scripts.backtest_real_binance import fetch_symbol_15m_history, resample_ohlcv

STEP = pd.Timedelta(minutes=15)


def journal_signals(path, mode):
    """Use only recorded, not retrospectively generated, review decisions."""
    signals = {}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for ts, raw in db.execute("SELECT created_at,chief_decision_json FROM committee_sessions "
                                  "WHERE mode=? AND trigger_type LIKE 'indicator_%' ORDER BY id", (mode,)):
            chief = json.loads(raw)
            for sig in chief.get("review_inputs", []):
                tick = pd.Timestamp(ts).tz_convert("UTC").ceil("15min")
                agreed = chief.get("symbol") == sig["symbol"] and chief.get("action") == sig["action"]
                signals.setdefault(tick, []).append(dict(sig, agreed=agreed))
    return signals


def indicator_signals(frames, stride=1):
    signals = {}
    for symbol, df in frames.items():
        h, h4 = resample_ohlcv(df, "1h"), resample_ohlcv(df, "4h")
        for i in range(560, len(df), stride):
            t = df.index[i]
            a, b = h.index.searchsorted(t - 4*STEP, "right"), h4.index.searchsorted(t - 16*STEP, "right")
            if b < 35:
                continue
            sig = summarize_symbol_confluence(detect_indicator_signals(
                symbol, df.iloc[i-240:i], h.iloc[max(a-240,0):a], df_4h=h4.iloc[max(b-120,0):b],
                require_real_taker=True, enforce_freshness=False))
            if sig:
                signals.setdefault(t, []).append(sig)
    return signals


def replay(frames, signals, *, settings=None, initial=10000.0, funding=None, approved_only=False, start=None):
    """Use one cash ledger and the production sizing and exposure checks for every symbol."""
    s = settings or AppSettings()
    s = s.model_copy(deep=True)
    s.trading.mode = "paper"
    risk = RiskEngine()
    fee, slip = s.trading.taker_fee_rate, s.trading.slippage_bps / 10000
    timeline = next(iter(frames.values())).index
    if not len(timeline) or not timeline.is_unique or not timeline.is_monotonic_increasing:
        raise ValueError("empty, duplicated or unordered market data")
    if not all(df.index.equals(timeline) for df in frames.values()) or not (timeline[1:] - timeline[:-1] == STEP).all():
        raise ValueError("15m data gap or misaligned symbols; repair the dataset before comparing")
    atr = {sym: compute_atr(df, 14) for sym, df in frames.items()}
    hourly = {sym: compute_atr(resample_ohlcv(df, "1h"), 14) for sym, df in frames.items()}
    cash = peak = day_start = initial
    day, halted, max_dd = None, False, 0.0
    positions, trades, skipped = {}, [], Counter()
    cooldown, last_loss, streak = None, {}, 0
    max_open = 0
    if start:
        timeline = timeline[timeline >= pd.Timestamp(start, tz="UTC")]
    if timeline.empty:
        raise ValueError("No bars in requested evaluation window")

    def equity(field):
        return cash + sum(p["dir"]*p["qty"]*(float(frames[k].at[t,field])-p["entry_price"])
                          for k,p in positions.items())

    def exit_qty(sym, p, qty, price):
        nonlocal cash
        fill = price * (1 - p["dir"] * slip)
        delta = qty * ((fill-p["entry_price"])*p["dir"] - fill*fee)
        cash += delta
        p["net"] += delta
        p["qty"] -= qty

    for t in timeline:
        if t.date() != day:
            day, day_start, halted = t.date(), equity("Open"), False
        for sym,p in positions.items():
            rate = (funding or {}).get((sym,t), 0.0)
            cost = rate*p["dir"]*p["qty"]*float(frames[sym].at[t, "Open"])
            p["net"] -= cost
            cash -= cost
        candidates = sorted(signals.get(t, []), key=lambda x: (-x.get("confluence_count",1),-x["confidence"],x["symbol"]))
        for sig in candidates:
            sym = sig["symbol"]
            if sym not in frames:
                raise ValueError(f"Missing candle data for {sym}")
            if approved_only and not sig.get("agreed"):
                skipped["AI未同向批准"] += 1
                continue
            direction = 1 if sig["action"] == "OPEN_LONG" else -1
            price = float(frames[sym].at[t,"Open"]) * (1+slip*direction)
            eq = equity("Open")
            available = min(cash,eq)-sum(p["margin_usdt"] for p in positions.values())
            atr_idx = hourly[sym].index.searchsorted(t-4*STEP, "right")-1
            a = float(hourly[sym].iloc[atr_idx]) if atr_idx >= 0 else 0
            cd = sym in last_loss and t-last_loss[sym] < pd.Timedelta(hours=s.risk.symbol_loss_cooldown_hours)
            audit = risk.audit_decision(
                s, dict(sig, order_type="MARKET", selected_strategy=sig["strategy"], indicator_direct=True),
                {"daily_start_equity":day_start, "halted_reason":"日熔断" if halted else None,
                 "cooldown_until":cooldown}, eq, max(0,available), list(positions.values()), [], price, a,
                data_source="binance_fapi", now_utc=t.to_pydatetime(), symbol_cooldown_info={"active":cd})
            if not audit.approved or not audit.sized_order:
                skipped[audit.checks[-1]["name"]] += 1
                continue
            order = audit.sized_order
            qty = order["quantity"]
            cash -= price*qty*fee
            positions[sym] = dict(order, qty=qty, net=-price*qty*fee, peak=price, first=False,
                                  init_sl=order["stop_loss"], dir=direction)
        max_open = max(max_open,len(positions))
        for sym,p in list(positions.items()):
            bar = frames[sym].loc[t]
            d = p["dir"]
            bad,good = (bar.Low,bar.High) if d==1 else (bar.High,bar.Low)
            if (bad-p["stop_loss"])*d <= 0:
                # Conservative tie break when the sequence within a bar is unknown.
                exit_qty(sym,p,p["qty"],min(p["stop_loss"],bar.Open) if d==1 else max(p["stop_loss"],bar.Open))
            else:
                if not p["first"] and (good-p["tp1_price"])*d >= 0:
                    exit_qty(sym,p,p["qty"]*s.risk.tp1_close_ratio,p["tp1_price"])
                    p["first"] = True
                    p["margin_usdt"] *= 1-s.risk.tp1_close_ratio
                    if s.risk.auto_breakeven_after_tp1:
                        p["stop_loss"] = p["entry_price"]*(1+d*BREAKEVEN_FEE_BUFFER)
                if (good-p["tp2_price"])*d >= 0:
                    exit_qty(sym,p,p["qty"],p["tp2_price"])
                if (good-p["peak"])*d > 0:
                    p["peak"] = float(good)
                if p["first"] and s.risk.trailing_stop_after_tp1:
                    p["stop_loss"] = compute_chandelier_sl(p["side"],p["entry_price"],p["init_sl"],
                        p["stop_loss"],p["peak"],bar.Close,atr[sym].at[t]) or p["stop_loss"]
            if t == timeline[-1] and p["qty"] > 0:
                exit_qty(sym,p,p["qty"],bar.Close)
            if p["qty"] <= 0:
                trades.append(p["net"])
                del positions[sym]
                if p["net"] < 0:
                    streak += 1
                    last_loss[sym] = t+STEP
                    if streak >= s.risk.max_consecutive_losses:
                        cooldown = (t+STEP+pd.Timedelta(hours=s.risk.cooldown_hours)).isoformat()
                elif p["net"] > 0:
                    streak, cooldown = 0, None
        eq = equity("Close")
        peak = max(peak,eq)
        max_dd = max(max_dd,(peak-eq)/peak*100)
        halted |= eq <= day_start*(1-s.risk.daily_loss_limit_pct/100)
    return dict(trades=len(trades), final_equity=round(float(cash),4), net=round(float(cash-initial),4),
                max_dd_at_close_pct=round(float(max_dd),3), peak_positions=max_open,
                rejected=dict(skipped), funding="provided" if funding else "excluded")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--symbols",default="BTCUSDT,ETHUSDT")
    ap.add_argument("--months",type=int,default=3)
    ap.add_argument("--start",help="UTC first evaluation day, YYYY-MM-DD")
    ap.add_argument("--journal",type=Path,help="Read recorded review candidates from a copy of trading.db")
    ap.add_argument("--mode",choices=("paper","live","testnet"),default="paper")
    ap.add_argument("--funding",type=Path,help="CSV: symbol,time_utc,rate (decimal per actual settlement)")
    args=ap.parse_args()
    frames = {sym:fetch_symbol_15m_history(sym,args.months) for sym in args.symbols.upper().split(",")}
    if any(df.empty for df in frames.values()):
        raise SystemExit("Incomplete market history")
    funding = {}
    if args.funding:
        for row in pd.read_csv(args.funding).itertuples():
            time = pd.to_datetime(row.time_utc,utc=True)
            if time != time.floor("15min"):
                raise ValueError("Funding event not aligned to 15m grid")
            funding[row.symbol,time] = float(row.rate)
    signals = journal_signals(args.journal,args.mode) if args.journal else indicator_signals(frames)
    if not any(t in next(iter(frames.values())).index for t in signals):
        raise SystemExit("No overlapping signals; check market dates and journal")
    for approved in ([False,True] if args.journal else [False]):
        print(json.dumps(dict(approval_filter=approved,**replay(frames,signals,start=args.start,
              approved_only=approved,funding=funding)),ensure_ascii=False))
