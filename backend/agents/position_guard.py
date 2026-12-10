"""High-frequency AI Position Guardian for active open positions (1m quant sentinel + N-min fast LLM review)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from backend.agents.llm_client import UnifiedLLMClient, llm_client
from backend.config import AppSettings
from backend.market.binance_data import BinanceMarketClient
from backend.market.indicators import summarize_timeframe

logger = logging.getLogger(__name__)

POSITION_GUARD_SYSTEM = """你是专业加密货币永续合约【高频持仓急救哨兵 (Position Guardian)】。
你的唯一职责是：每隔 1~5 分钟盯着当前**已经开出的活跃持仓**，根据最新 5m + 15m + 1H K线结构、量能异动、BTC 同步走势和当前浮盈亏，果断判断是否需要提前干预，防止利润大幅回吐或硬扛止损！

【极其重要的铁律】
1. 严禁因为 5m 级别的普通正常波动就恐慌平仓（防止洗盘洗下车）！只有出现**明确破位、反向放量吞没、BTC 突然带崩/带飞、或趋势动能彻底衰竭**时才出手。
2. 允许的 4 种动作：
   - "HOLD": 结构完好，继续持有等待原定 TP1/TP2 或硬止损。
   - "CLOSE_NOW": 情况明显不对（如放量跌破 5m/15m 关键支撑、反向强势吞没、BTC 急跌带崩多单，或大幅浮盈后出现明显见顶/见底反转信号），立刻市价平仓止损或落袋为安！
   - "TIGHTEN_SL": 当前已经盈利或小幅浮盈，但短线动能走弱，不想轻易被洗掉也不愿回吐利润 -> 给出更紧的 new_stop_loss（多单只能上移且低于现价至少0.3%，空单只能下移且高于现价至少0.3%）。
   - "FLIP_REVERSE": 【仅当 allow_reverse=true 且 confidence >= 80 时可用！】不仅原方向逻辑彻底失效，而且反方向出现极高胜率的放量突破/反转，先市价平掉旧仓，再立刻反手开相反方向仓位（必须给出合理的 stop_loss / take_profit_1 / take_profit_2，且符合高杠杆防爆仓止损距离限制）。
3. 如果 allow_reverse=false，严禁输出 FLIP_REVERSE（遇到反转请改为输出 CLOSE_NOW）。

严格只输出 JSON 对象，格式如下：
{
  "market_pulse": "一句话总结当前 BTC 5m 走势与盘面突发变化",
  "decisions": [
    {
      "symbol": "ETHUSDT",
      "action": "HOLD | CLOSE_NOW | TIGHTEN_SL | FLIP_REVERSE",
      "confidence": 0到100整数,
      "new_stop_loss": null或数字(仅TIGHTEN_SL需要),
      "reverse_stop_loss": null或数字(仅FLIP_REVERSE需要),
      "reverse_tp1": null或数字(仅FLIP_REVERSE需要),
      "reverse_tp2": null或数字(仅FLIP_REVERSE需要),
      "reason": "不超过60字中文核心判断依据（写明具体5m/15m量价或BTC依据）"
    }
  ]
}"""


def detect_position_anomaly(
    pos: dict[str, Any],
    tf_5m: dict[str, Any],
    tf_15m: dict[str, Any],
    btc_5m: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Zero-cost deterministic 1-minute anomaly check for an open position."""
    alerts: list[str] = []
    side = pos["side"]
    entry = float(pos["entry_price"])
    sl = float(pos["stop_loss"])
    px = float(tf_5m["price"])
    lev = max(float(pos.get("leverage") or 1.0), 1.0)

    move_pct = ((px - entry) / entry * 100.0) if side == "LONG" else ((entry - px) / entry * 100.0)
    roi_pct = move_pct * lev

    # 1. Rapid drawdown approaching stop-loss (>= 55% of SL distance consumed) or ROI <= -25%
    # Skip SL-progress check once SL has already moved to/past breakeven (prevents tiny |entry - sl| false alarms!)
    breakeven_done = bool(pos.get("breakeven_moved")) or (side == "LONG" and sl >= entry) or (side == "SHORT" and sl <= entry)
    sl_dist = abs(entry - sl)
    if not breakeven_done and sl_dist > 0:
        adverse = (entry - px) if side == "LONG" else (px - entry)
        sl_progress = adverse / sl_dist
        if sl_progress >= 0.55:
            alerts.append(f"价格已走完止损距离的 {sl_progress * 100:.0f}% (ROI {roi_pct:+.1f}%)")
    if roi_pct <= -25.0:
        alerts.append(f"高杠杆浮亏扩大至 {roi_pct:.1f}% ROI")

    # 2. 5m high-volume break against our position direction
    vol5 = float(tf_5m.get("vol_ratio") or 1.0)
    ema20_5 = float(tf_5m.get("ema20") or px)
    rsi5 = float(tf_5m.get("rsi14") or 50.0)
    if side == "LONG" and px < ema20_5 and vol5 >= 1.8 and rsi5 < 42:
        alerts.append(f"5m 放量({vol5:.1f}x)跌破 EMA20 且 RSI 走弱({rsi5:.0f})")
    elif side == "SHORT" and px > ema20_5 and vol5 >= 1.8 and rsi5 > 58:
        alerts.append(f"5m 放量({vol5:.1f}x)突破 EMA20 且 RSI 走强({rsi5:.0f})")

    # 3. 15m structure momentum reversal
    macd15 = float(tf_15m.get("macd_hist") or 0.0)
    vol15 = float(tf_15m.get("vol_ratio") or 1.0)
    if side == "LONG" and px < float(tf_15m.get("ema20") or px) and macd15 < 0 and vol15 >= 1.6 and roi_pct < -8.0:
        alerts.append(f"15m 均线失守伴随放量({vol15:.1f}x)")
    elif side == "SHORT" and px > float(tf_15m.get("ema20") or px) and macd15 > 0 and vol15 >= 1.6 and roi_pct < -8.0:
        alerts.append(f"15m 均线突破伴随放量({vol15:.1f}x)")

    # 4. BTC sudden 5m shock against position direction (>= 0.65% against us)
    btc_ret = float(btc_5m.get("recent_bar_change_pct") or 0.0)
    if side == "LONG" and btc_ret <= -0.65:
        alerts.append(f"BTC 5m 突发急跌 {btc_ret:.2f}%，多单联动风险")
    elif side == "SHORT" and btc_ret >= 0.65:
        alerts.append(f"BTC 5m 突发急拉 +{btc_ret:.2f}%，空单逼空风险")

    return (len(alerts) > 0), alerts


class PositionGuardian:
    """Fast single-call AI reviewer monitoring open positions every 1~5 minutes."""

    def __init__(
        self,
        market: BinanceMarketClient,
        client: UnifiedLLMClient = llm_client,
    ) -> None:
        self.market = market
        self.client = client

    async def inspect_positions(
        self,
        open_positions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Fetch 5m/15m/1H snapshots for held symbols + BTC 5m and run zero-cost anomaly detection."""
        symbols = list({p["symbol"] for p in open_positions})
        btc_df_5m = await self.market.get_klines("BTCUSDT", "5m", 30)
        btc_5m = summarize_timeframe(btc_df_5m, "5m")
        if len(btc_df_5m) >= 3:
            c_now = float(btc_df_5m["Close"].iloc[-1])
            c_prev = float(btc_df_5m["Close"].iloc[-3])
            btc_5m["recent_bar_change_pct"] = round((c_now - c_prev) / max(c_prev, 1e-9) * 100.0, 3)
        else:
            btc_5m["recent_bar_change_pct"] = 0.0

        async def _load_sym(sym: str) -> tuple[str, dict[str, Any]]:
            df5, df15, df1h = await asyncio.gather(
                self.market.get_klines(sym, "5m", 45),
                self.market.get_klines(sym, "15m", 45),
                self.market.get_klines(sym, "1h", 40),
            )
            return sym, {
                "tf_5m": summarize_timeframe(df5, "5m"),
                "tf_15m": summarize_timeframe(df15, "15m"),
                "tf_1h": summarize_timeframe(df1h, "1h"),
            }

        loaded = dict(await asyncio.gather(*(_load_sym(s) for s in symbols)))
        anomalies: dict[str, list[str]] = {}
        for pos in open_positions:
            sym = pos["symbol"]
            snap = loaded[sym]
            trig, reasons = detect_position_anomaly(pos, snap["tf_5m"], snap["tf_15m"], btc_5m)
            if trig:
                anomalies[sym] = reasons

        return {
            "btc_5m": btc_5m,
            "snapshots": loaded,
            "anomalies": anomalies,
            "any_anomaly": bool(anomalies),
        }

    async def evaluate_with_ai(
        self,
        settings: AppSettings,
        open_positions: list[dict[str, Any]],
        inspection: dict[str, Any],
    ) -> dict[str, Any]:
        """Run one fast LLM call across all open positions to decide HOLD / CLOSE_NOW / TIGHTEN_SL / FLIP_REVERSE."""
        t0 = time.perf_counter()
        llm_cfg = settings.llm
        # Use fast analyst route (gemini-3.5-flash-lite with automatic DeepSeek failover)
        route = llm_cfg.routes.get("risk_challenger") or llm_cfg.routes["chief_trader"]

        risk = settings.risk
        fixed_lev = float(risk.fixed_leverage) if risk.position_sizing_mode == "fixed_margin" else float(risk.max_leverage)
        max_safe_sl = (
            min(risk.max_sl_distance_pct, round((100.0 / max(fixed_lev, 1.0)) * 0.78, 2))
            if risk.position_sizing_mode == "fixed_margin"
            else risk.max_sl_distance_pct
        )

        pos_payload = []
        for pos in open_positions:
            sym = pos["symbol"]
            snap = inspection["snapshots"][sym]
            px = float(snap["tf_5m"]["price"])
            entry = float(pos["entry_price"])
            lev = max(float(pos.get("leverage") or 1.0), 1.0)
            move_pct = ((px - entry) / entry * 100.0) if pos["side"] == "LONG" else ((entry - px) / entry * 100.0)
            pos_payload.append(
                {
                    "symbol": sym,
                    "side": pos["side"],
                    "leverage": lev,
                    "entry_price": entry,
                    "current_price": px,
                    "move_pct": round(move_pct, 3),
                    "roi_pct": round(move_pct * lev, 2),
                    "stop_loss": float(pos["stop_loss"]),
                    "tp1_price": float(pos["tp1_price"]),
                    "tp2_price": float(pos["tp2_price"]),
                    "tp1_hit": bool(pos.get("tp1_hit")),
                    "strategy": pos.get("strategy"),
                    "opened_at": pos.get("opened_at"),
                    "quant_alerts": inspection["anomalies"].get(sym, []),
                    "tf_5m": snap["tf_5m"],
                    "tf_15m": snap["tf_15m"],
                    "tf_1h_summary": {
                        "ema_alignment": snap["tf_1h"]["ema_alignment"],
                        "rsi14": snap["tf_1h"]["rsi14"],
                        "nearest_support": snap["tf_1h"]["nearest_support"],
                        "nearest_resistance": snap["tf_1h"]["nearest_resistance"],
                    },
                }
            )

        user_prompt = json.dumps(
            {
                "allow_reverse": settings.trading.position_guard_allow_reverse,
                "max_safe_reverse_sl_pct": max_safe_sl,
                "min_rr_ratio": risk.min_rr_ratio,
                "btc_5m_pulse": inspection["btc_5m"],
                "open_positions": pos_payload,
            },
            ensure_ascii=False,
            indent=2,
        )

        res = await self.client.call_json(llm_cfg, route, POSITION_GUARD_SYSTEM, user_prompt)
        data = res["data"]
        return {
            "market_pulse": data.get("market_pulse", ""),
            "decisions": data.get("decisions", []) if isinstance(data.get("decisions"), list) else [],
            "model": f"{res['provider']}/{res['model']}",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }
