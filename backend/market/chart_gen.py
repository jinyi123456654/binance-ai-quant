"""Institutional dark-mode dual-timeframe K-line PNG chart renderer for Gemini Vision & Web UI."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd

from backend.config import CHARTS_DIR
from backend.market.indicators import classify_market_regime, detect_support_resistance, enrich_dataframe


def _build_dark_style():
    mc = mpf.make_marketcolors(
        up="#0ECB81",
        down="#F6465D",
        edge={"up": "#0ECB81", "down": "#F6465D"},
        wick={"up": "#0ECB81", "down": "#F6465D"},
        volume={"up": "#0ECB81", "down": "#F6465D"},
    )
    return mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        marketcolors=mc,
        facecolor="#0E1217",
        figcolor="#0B0E11",
        edgecolor="#242C38",
        gridcolor="#1B222C",
        gridstyle=":",
        y_on_right=True,
        rc={
            "axes.facecolor": "#0E1217",
            "axes.edgecolor": "#242C38",
            "axes.labelcolor": "#94A3B8",
            "xtick.color": "#94A3B8",
            "ytick.color": "#CBD5E1",
            "font.size": 8.5,
        },
    )


def render_dual_kline_chart(
    symbol: str,
    df_4h: pd.DataFrame,
    df_1h: pd.DataFrame,
    meta: dict[str, Any] | None = None,
    open_position: dict[str, Any] | None = None,
    output_dir: Path = CHARTS_DIR,
) -> dict[str, str]:
    """Render side-by-side 4H Macro & 1H Tactical K-line chart with EMAs, BB, S/R lines, Volume & RSI.

    Returns dict with keys: filename, file_path, web_url, base64_png.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{ts_tag}_{symbol}.png"
    file_path = output_dir / filename

    e4 = enrich_dataframe(df_4h).tail(60)
    e1 = enrich_dataframe(df_1h).tail(72)
    sr4 = detect_support_resistance(e4, max_levels=2)
    sr1 = detect_support_resistance(e1, max_levels=3)

    style = _build_dark_style()
    fig = plt.figure(figsize=(15.5, 8.4), dpi=135, facecolor="#0B0E11")
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[4.3, 1.15, 1.3],
        width_ratios=[1, 1.12],
        hspace=0.07,
        wspace=0.15,
        left=0.035,
        right=0.935,
        top=0.89,
        bottom=0.075,
    )

    ax4_price = fig.add_subplot(gs[0, 0])
    ax4_vol = fig.add_subplot(gs[1, 0], sharex=ax4_price)
    ax4_rsi = fig.add_subplot(gs[2, 0], sharex=ax4_price)

    ax1_price = fig.add_subplot(gs[0, 1])
    ax1_vol = fig.add_subplot(gs[1, 1], sharex=ax1_price)
    ax1_rsi = fig.add_subplot(gs[2, 1], sharex=ax1_price)

    _plot_panel(e4, sr4, ax4_price, ax4_vol, ax4_rsi, style, "4H MACRO STRUCTURE", open_position=open_position)
    _plot_panel(e1, sr1, ax1_price, ax1_vol, ax1_rsi, style, "1H TACTICAL ENTRY & S/R", open_position=open_position)

    # Top Title Banner
    meta = meta or {}
    price = float(e1["Close"].iloc[-1])
    chg = float(meta.get("change_pct", 0.0) or 0.0)
    fr = meta.get("funding_rate_pct")
    adx = float(e1["adx14"].iloc[-1])
    ker = float(e1["ker14"].iloc[-1])
    chop = float(e1["chop14"].iloc[-1])
    regime = classify_market_regime(e1)
    sqz_on = bool(e1["squeeze_on"].iloc[-1])
    sqz_rel = bool(e1["squeeze_release"].iloc[-1])
    sqz_lbl = "SQZ-REL" if sqz_rel else ("SQZ-ON" if sqz_on else "SQZ-OFF")
    fr_str = f"Funding {fr:+.4f}%" if fr is not None else "Funding N/A"
    chg_color = "#0ECB81" if chg >= 0 else "#F6465D"
    regime_color = "#0ECB81" if regime == "TRENDING_UP" else ("#F6465D" if regime == "TRENDING_DOWN" else ("#F0B90B" if regime == "SQUEEZE_COIL" else "#94A3B8"))
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    price_str = f"${price:,.4f}" if price < 10 else (f"${price:,.3f}" if price < 1000 else f"${price:,.2f}")

    fig.text(0.035, 0.948, f"{symbol} PERP  |  {price_str}", color="#F8FAFC", fontsize=13.5, fontweight="bold")
    fig.text(0.285, 0.949, f"24H {chg:+.2f}%", color=chg_color, fontsize=11.0, fontweight="bold")
    fig.text(0.385, 0.949, f"{fr_str}  |  ADX {adx:.1f}  |  KER {ker:.2f}  |  CHOP {chop:.1f}  |", color="#94A3B8", fontsize=9.0)
    fig.text(0.705, 0.949, f"{regime} ({sqz_lbl})", color=regime_color, fontsize=9.0, fontweight="bold")
    fig.text(0.935, 0.949, now_str, color="#64748B", fontsize=8.8, ha="right")
    fig.text(0.035, 0.916, "EMA20(Gold)   EMA50(Cyan)   EMA200(Slate)   VWAP(Magenta Dashed)   BB(20,2 Dotted)", color="#64748B", fontsize=8.2)

    fig.savefig(file_path, facecolor="#0B0E11", dpi=135)
    plt.close(fig)

    b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return {
        "filename": filename,
        "file_path": str(file_path),
        "web_url": f"/charts/{filename}",
        "base64_png": b64,
    }


def _style_dark_axis(ax, show_x_labels: bool = False) -> None:
    ax.set_facecolor("#0E1217")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("left")
    ax.grid(True, linestyle=":", color="#1E293B", alpha=0.85, linewidth=0.7)
    ax.tick_params(axis="y", colors="#CBD5E1", labelsize=8.2, length=3)
    ax.tick_params(axis="x", colors="#94A3B8", labelsize=7.8, labelbottom=show_x_labels, length=3 if show_x_labels else 0)
    ax.yaxis.label.set_color("#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#242C38")
        spine.set_linewidth(0.85)


def _plot_panel(
    edf: pd.DataFrame,
    sr: dict[str, Any],
    ax_p,
    ax_v,
    ax_r,
    style,
    title: str,
    open_position: dict[str, Any] | None = None,
) -> None:
    addplots = [
        mpf.make_addplot(edf["ema20"], ax=ax_p, color="#F0B90B", width=1.25),
        mpf.make_addplot(edf["ema50"], ax=ax_p, color="#38BDF8", width=1.15),
        mpf.make_addplot(edf["ema200"], ax=ax_p, color="#94A3B8", width=1.0, linestyle="--"),
        mpf.make_addplot(edf["vwap"], ax=ax_p, color="#E879F9", width=1.05, linestyle="--"),
        mpf.make_addplot(edf["bb_upper"], ax=ax_p, color="#64748B", width=0.7, linestyle=":"),
        mpf.make_addplot(edf["bb_lower"], ax=ax_p, color="#64748B", width=0.7, linestyle=":"),
    ]

    mpf.plot(
        edf,
        type="candle",
        ax=ax_p,
        volume=ax_v,
        addplot=addplots,
        style=style,
        show_nontrading=False,
        datetime_format="%m-%d %H:%M",
        xrotation=0,
    )

    # Explicitly enforce obsidian dark axes styling (mplfinance ignores style rc on external axes)
    _style_dark_axis(ax_p, show_x_labels=False)
    _style_dark_axis(ax_v, show_x_labels=False)
    _style_dark_axis(ax_r, show_x_labels=True)

    # Soften volume bar alpha & remove harsh bar borders
    for patch in ax_v.patches:
        patch.set_alpha(0.65)
        patch.set_edgecolor("none")

    ax_p.set_title(title, loc="left", color="#E2E8F0", fontsize=10, fontweight="bold", pad=6)
    ax_p.set_ylabel("")
    ax_v.set_ylabel("VOL", color="#64748B", fontsize=7.5)

    # Draw Support (Green) & Resistance (Red) horizontal levels with high-contrast label pills
    x_max = len(edf) - 1
    pill_box = {"facecolor": "#0B0E11", "alpha": 0.88, "edgecolor": "none", "pad": 1.6}
    for idx, sup in enumerate(sr.get("supports", [])):
        ax_p.axhline(sup, color="#0ECB81", linestyle="--", linewidth=0.95, alpha=0.82)
        ax_p.text(0.8, sup, f" S{idx+1} {sup:g} ", color="#0ECB81", fontsize=7.6, va="bottom", fontweight="bold", bbox=pill_box)
    for idx, res in enumerate(sr.get("resistances", [])):
        ax_p.axhline(res, color="#F6465D", linestyle="--", linewidth=0.95, alpha=0.82)
        ax_p.text(0.8, res, f" R{idx+1} {res:g} ", color="#F6465D", fontsize=7.6, va="top", fontweight="bold", bbox=pill_box)

    # Overlay open position entry/SL/TP if active
    if open_position:
        ep = float(open_position.get("entry_price", 0))
        sl = float(open_position.get("stop_loss", 0))
        tp1 = float(open_position.get("tp1_price", 0))
        if ep > 0:
            ax_p.axhline(ep, color="#F0B90B", linestyle="-", linewidth=1.3, alpha=0.95)
            ax_p.text(x_max * 0.62, ep, f" ENTRY {ep:g} ", color="#F0B90B", fontsize=7.8, fontweight="bold", bbox=pill_box)
        if sl > 0:
            ax_p.axhline(sl, color="#F6465D", linestyle="-.", linewidth=1.1, alpha=0.9)
            ax_p.text(x_max * 0.62, sl, f" SL {sl:g} ", color="#F6465D", fontsize=7.8, fontweight="bold", bbox=pill_box)
        if tp1 > 0:
            ax_p.axhline(tp1, color="#0ECB81", linestyle="-.", linewidth=1.1, alpha=0.9)
            ax_p.text(x_max * 0.62, tp1, f" TP1 {tp1:g} ", color="#0ECB81", fontsize=7.8, fontweight="bold", bbox=pill_box)

    # RSI subplot
    x_vals = list(range(len(edf)))
    ax_r.plot(x_vals, edf["rsi14"].values, color="#F0B90B", linewidth=1.2)
    ax_r.axhline(70, color="#F6465D", linestyle=":", linewidth=0.85, alpha=0.75)
    ax_r.axhline(30, color="#0ECB81", linestyle=":", linewidth=0.85, alpha=0.75)
    ax_r.fill_between(x_vals, 30, 70, color="#1E293B", alpha=0.3)
    ax_r.set_ylim(10, 90)
    ax_r.set_yticks([30, 50, 70])
    ax_r.set_ylabel("RSI", color="#64748B", fontsize=7.5)

    # Clean, evenly spaced UTC timestamp ticks on bottom RSI axis
    step = max(1, len(edf) // 5)
    ticks = list(range(0, len(edf), step))
    labels = [edf.index[i].strftime("%m-%d %H:%M") for i in ticks]
    ax_r.set_xticks(ticks)
    ax_r.set_xticklabels(labels, color="#94A3B8", fontsize=7.5)
