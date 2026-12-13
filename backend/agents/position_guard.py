"""High-frequency AI Position Guardian for active open positions (1m quant sentinel + N-min fast LLM review)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

from backend.agents.llm_client import UnifiedLLMClient, llm_client
from backend.agents.schemas import GuardianReportSchema
from backend.config import AppSettings
from backend.market.binance_data import BinanceMarketClient
from backend.market.indicators import summarize_timeframe

logger = logging.getLogger(__name__)

POSITION_GUARD_SYSTEM = """你是专业加密货币永续合约【高频持仓急救哨兵 (Position Guardian)】。
你的唯一职责是：每隔 1~5 分钟盯着当前**已经开出的活跃持仓**，根据最新 5m + 15m + 1H K线结构、量能与订单流异动（`taker_buy_pct`、`cvd_48`、`cvd_div`）、`peak_price` 极值回撤、`hold_minutes` 持仓时长、`next_funding_minutes` 资金费率结算窗口、BTC 同步走势和当前浮盈亏，果断判断是否需要提前干预，防止利润大幅回吐、死水横盘磨费率或硬扛止损！

【极其重要的铁律】
1. **严禁恐慌割肉与被 5m 杂波洗下车！** 亏损单严禁因为“逼近止损(60%~90%)”或“5m 跌破/突破 EMA20”就提前市价割肉（交易所已挂好结构硬止损，提前割肉既照样吃大亏又永远错失反抽盈利）！
2. 只有出现以下 **硬核异动** 时才允许 `CLOSE_NOW`：
   - BTC 突发崩盘级急动（>= 0.85%）、15m SuperTrend 放量反转确认；
   - 持仓已超过 240 分钟（4小时）、尚未触及 TP1（`tp1_hit=false`）且价格变动始终不足 0.5%（死水横盘消耗机会成本与费率）；
   - 距离不利资金费率结算不足 20 分钟且浮盈垫薄（ROI < 2%）。
3. **盈利单绝不轻易市价平仓**，优先 `HOLD` 或用 `TIGHTEN_SL` 参照 `peak_price` 与 15m ATR（Chandelier 思路）阶梯收紧止损锁住大部分波段利润，安心奔向 TP2。
4. 允许的 4 种动作：
   - "HOLD": 结构未彻底破坏或处于正常波动区间，继续持有交给硬止损与 TP1/TP2。
   - "CLOSE_NOW": 仅当出现 BTC 崩盘级急动、15m SuperTrend 放量反转、4h 死水超时或不利高费率结算前，才允许市价平仓。
   - "TIGHTEN_SL": 当前已经盈利且脱离成本，但短线动能走弱时，给出更紧的 new_stop_loss（多单只能上移且低于现价至少0.3%，空单只能下移且高于现价至少0.3%）。
   - "FLIP_REVERSE": 【仅当 allow_reverse=true 且 confidence >= 80 时可用！】不仅原方向逻辑彻底失效，而且反方向出现强确认的放量突破/反转，先市价平掉旧仓，再立刻反手开相反方向仓位（必须给出合理的 stop_loss / take_profit_1 / take_profit_2，且符合高杠杆防爆仓止损距离限制）。
5. 如果 allow_reverse=false，严禁输出 FLIP_REVERSE（遇到反转请改为输出 CLOSE_NOW）。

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
      "reason": "不超过60字中文核心判断依据（写明具体5m/15m量价、CVD/时间止损或BTC依据）"
    }
  ]
}"""


def _calc_hold_minutes(opened_at: Any, now: datetime) -> float | None:
    if not opened_at:
        return None
    try:
        opened_dt = datetime.fromisoformat(str(opened_at))
        if opened_dt.tzinfo is None:
            opened_dt = opened_dt.replace(tzinfo=timezone.utc)
        return max(0.0, (now - opened_dt).total_seconds() / 60.0)
    except Exception:
        return None


def detect_position_anomaly(
    pos: dict[str, Any],
    tf_5m: dict[str, Any],
    tf_15m: dict[str, Any],
    btc_5m: dict[str, Any],
    funding_rate_pct: float | None = None,
    now_utc: datetime | None = None,
) -> tuple[bool, list[str]]:
    """Zero-cost deterministic 1-minute anomaly check for an open position."""
    alerts: list[str] = []
    now = now_utc or datetime.now(timezone.utc)
    side = pos["side"]
    entry = float(pos["entry_price"])
    sl = float(pos["stop_loss"])
    px = float(tf_5m["price"])
    lev = max(float(pos.get("leverage") or 1.0), 1.0)

    move_pct = ((px - entry) / entry * 100.0) if side == "LONG" else ((entry - px) / entry * 100.0)
    roi_pct = move_pct * lev

    # 1. Extreme ROI crash emergency only (do NOT alarm on routine 55%~90% SL progress; let exchange hard SL work)
    if roi_pct <= -35.0:
        alerts.append(f"高杠杆浮亏扩大至 {roi_pct:.1f}% ROI")

    # 2. 15m structure momentum breakdown (tightened to avoid routine 5m noise)
    macd15 = float(tf_15m.get("macd_hist") or 0.0)
    vol15 = float(tf_15m.get("vol_ratio") or 1.0)
    if side == "LONG" and px < float(tf_15m.get("ema20") or px) and macd15 < 0 and vol15 >= 1.8 and roi_pct < -12.0:
        alerts.append(f"15m 均线失守伴随放量({vol15:.1f}x)")
    elif side == "SHORT" and px > float(tf_15m.get("ema20") or px) and macd15 > 0 and vol15 >= 1.8 and roi_pct < -12.0:
        alerts.append(f"15m 均线突破伴随放量({vol15:.1f}x)")

    # 3. BTC sudden 5m crash/spike shock against position direction (>= 0.85% against us)
    btc_ret = float(btc_5m.get("recent_bar_change_pct") or 0.0)
    if side == "LONG" and btc_ret <= -0.85:
        alerts.append(f"BTC 5m 突发急跌 {btc_ret:.2f}%，多单联动风险")
    elif side == "SHORT" and btc_ret >= 0.85:
        alerts.append(f"BTC 5m 突发急拉 +{btc_ret:.2f}%，空单逼空风险")

    # 4. Time-Stop: held > 240 min (4h), TP1 not hit, and price stuck within +-0.5%
    hold_mins = _calc_hold_minutes(pos.get("opened_at"), now)
    if hold_mins is not None and not pos.get("tp1_hit") and hold_mins > 240.0 and abs(move_pct) < 0.5:
        alerts.append(f"时间止损预警：持仓已达 {hold_mins / 60.0:.1f}h 未破 TP1 且横盘(变动 {move_pct:+.2f}%)")

    # 5. Unfavorable funding rate pre-settlement alert (< 20 min before UTC 00/08/16 and ROI < 2.0%)
    fr_pct = funding_rate_pct if funding_rate_pct is not None else pos.get("funding_rate_pct")
    if fr_pct is not None:
        fr_val = float(fr_pct)
        mins_to_settle = ((8 - (now.hour % 8)) * 60) - now.minute - (now.second / 60.0)
        unfavorable_fr = (side == "LONG" and fr_val >= 0.03) or (side == "SHORT" and fr_val <= -0.03)
        if 0.0 < mins_to_settle < 20.0 and unfavorable_fr and roi_pct < 2.0:
            alerts.append(
                f"不利资金费率预警：距结算 {mins_to_settle:.0f}m，费率 {fr_val:+.4f}% 且浮盈垫不足(ROI {roi_pct:+.1f}%)"
            )

    # 6. 15m structure break: SuperTrend flipped against position with high volume
    st_dir = str(tf_15m.get("supertrend_dir") or "").upper()
    st_flip = str(tf_15m.get("supertrend_flip") or "")
    if vol15 >= 1.6:
        if side == "LONG" and (st_flip == "翻空" or (st_dir == "BEAR" and "supertrend_flip" not in tf_15m)):
            alerts.append(f"15m SuperTrend 放量({vol15:.1f}x)翻空，多头结构破坏")
        elif side == "SHORT" and (st_flip == "翻多" or (st_dir == "BULL" and "supertrend_flip" not in tf_15m)):
            alerts.append(f"15m SuperTrend 放量({vol15:.1f}x)翻多，空头结构破坏")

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
        self._deriv_cache: dict[str, tuple[float, float | None]] = {}

    async def _get_funding_rate_pct(self, sym: str) -> float | None:
        now_ts = time.time()
        cached = self._deriv_cache.get(sym)
        if cached and (now_ts - cached[0]) < 300:
            return cached[1]
        try:
            deriv = await self.market.get_derivatives_metrics(sym)
            fr = deriv.get("funding_rate_pct")
            fr_val = float(fr) if fr is not None else None
            self._deriv_cache[sym] = (now_ts, fr_val)
            return fr_val
        except Exception:
            return cached[1] if cached else None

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
            df5, df15, df1h, fr_pct = await asyncio.gather(
                self.market.get_klines(sym, "5m", 45),
                self.market.get_klines(sym, "15m", 60),
                self.market.get_klines(sym, "1h", 60),
                self._get_funding_rate_pct(sym),
            )
            from backend.market.binance_data import worst_data_source
            return sym, {
                "data_source": worst_data_source(df5.attrs.get("data_source"), df15.attrs.get("data_source"), df1h.attrs.get("data_source")),
                "tf_5m": summarize_timeframe(df5, "5m"),
                "tf_15m": summarize_timeframe(df15, "15m"),
                "tf_1h": summarize_timeframe(df1h, "1h"),
                "funding_rate_pct": fr_pct,
            }

        loaded = dict(await asyncio.gather(*(_load_sym(s) for s in symbols)))
        anomalies: dict[str, list[str]] = {}
        for pos in open_positions:
            sym = pos["symbol"]
            snap = loaded[sym]
            trig, reasons = detect_position_anomaly(
                pos,
                snap["tf_5m"],
                snap["tf_15m"],
                btc_5m,
                funding_rate_pct=snap.get("funding_rate_pct"),
            )
            if trig:
                anomalies[sym] = reasons

        return {
            "btc_5m": btc_5m,
            "snapshots": loaded,  # each snapshot carries worst data_source (see below)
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
        # Use fast analyst route (gemini-2.5-flash-lite with automatic DeepSeek failover)
        route = llm_cfg.routes.get("risk_challenger") or llm_cfg.routes["chief_trader"]

        risk = settings.risk
        fixed_lev = float(risk.fixed_leverage) if risk.position_sizing_mode == "fixed_margin" else float(risk.max_leverage)
        max_safe_sl = (
            min(risk.max_sl_distance_pct, round((100.0 / max(fixed_lev, 1.0)) * 0.78, 2))
            if risk.position_sizing_mode == "fixed_margin"
            else risk.max_sl_distance_pct
        )

        now_utc = datetime.now(timezone.utc)
        next_funding_minutes = round(((8 - (now_utc.hour % 8)) * 60) - now_utc.minute - (now_utc.second / 60.0), 1)

        pos_payload = []
        for pos in open_positions:
            sym = pos["symbol"]
            snap = inspection["snapshots"][sym]
            tf5 = snap.get("tf_5m", {})
            tf15 = snap.get("tf_15m", {})
            tf1h = snap.get("tf_1h", {})
            px = float(tf5["price"])
            entry = float(pos["entry_price"])
            lev = max(float(pos.get("leverage") or 1.0), 1.0)
            move_pct = ((px - entry) / entry * 100.0) if pos["side"] == "LONG" else ((entry - px) / entry * 100.0)
            raw_peak = pos.get("peak_price")
            if raw_peak is not None and float(raw_peak) > 0:
                peak_px = float(raw_peak)
            else:
                peak_px = max(entry, px) if pos["side"] == "LONG" else min(entry, px)
            hold_mins = _calc_hold_minutes(pos.get("opened_at"), now_utc)
            pos_payload.append(
                {
                    "symbol": sym,
                    "side": pos["side"],
                    "leverage": lev,
                    "entry_price": entry,
                    "current_price": px,
                    "peak_price": round(peak_px, 6),
                    "hold_minutes": round(hold_mins, 1) if hold_mins is not None else 0.0,
                    "move_pct": round(move_pct, 3),
                    "roi_pct": round(move_pct * lev, 2),
                    "stop_loss": float(pos["stop_loss"]),
                    "tp1_price": float(pos["tp1_price"]),
                    "tp2_price": float(pos["tp2_price"]),
                    "tp1_hit": bool(pos.get("tp1_hit")),
                    "strategy": pos.get("strategy"),
                    "opened_at": pos.get("opened_at"),
                    "taker_buy_pct": tf15.get("taker_buy_pct", 50.0),
                    "cvd_48": tf15.get("cvd_48", 0.0),
                    "cvd_div": tf15.get("cvd_div", "NONE"),
                    "funding_rate_pct": snap.get("funding_rate_pct"),
                    "next_funding_minutes": next_funding_minutes,
                    "quant_alerts": inspection["anomalies"].get(sym, []),
                    "tf_5m": tf5,
                    "tf_15m": tf15,
                    "tf_1h_summary": {
                        "ema_alignment": tf1h.get("ema_alignment"),
                        "rsi14": tf1h.get("rsi14"),
                        "regime": tf1h.get("regime"),
                        "ker14": tf1h.get("ker14"),
                        "chop14": tf1h.get("chop14"),
                        "nearest_support": tf1h.get("nearest_support"),
                        "nearest_resistance": tf1h.get("nearest_resistance"),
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

        res = await self.client.call_json(
            llm_cfg,
            route,
            POSITION_GUARD_SYSTEM,
            user_prompt,
            response_schema=GuardianReportSchema,
            role="position_guardian",
            daily_token_budget=settings.trading.daily_token_budget,
        )
        data = res["data"] if isinstance(res.get("data"), dict) else {}
        allow_reverse = bool(settings.trading.position_guard_allow_reverse)
        open_syms = [str(pos["symbol"]).upper() for pos in open_positions]

        def _hold_all(reason: str) -> list[dict[str, Any]]:
            return [
                {"symbol": sym, "action": "HOLD", "confidence": 0, "reason": reason}
                for sym in open_syms
            ]

        # P1 fail-closed: degraded/parse_error or schema-invalid guardian output
        # must never produce CLOSE_NOW / FLIP_REVERSE -- everything HOLDs and the
        # exchange hard SL/TP stays in charge.
        degraded = bool(data.get("degraded") or data.get("parse_error"))
        decisions: list[dict[str, Any]] = []
        if degraded:
            logger.error("GUARDIAN OUTPUT DEGRADED -- fail-closed HOLD for %s", open_syms)
            decisions = _hold_all("哨兵模型输出解析失败，fail-closed 保持持有交硬止损处理")
        else:
            try:
                report = GuardianReportSchema.model_validate(data)
            except Exception as exc:
                logger.error("GUARDIAN SCHEMA INVALID (%s) -- fail-closed HOLD for %s", exc, open_syms)
                degraded = True
                decisions = _hold_all("哨兵输出未通过 Schema 校验，fail-closed 保持持有")
            else:
                seen: set[str] = set()
                for dec in report.decisions:
                    d = dec.model_dump()
                    sym = d["symbol"]
                    if sym not in open_syms or sym in seen:
                        continue
                    seen.add(sym)
                    act, conf = d["action"], int(d["confidence"])
                    # Weak/disallowed destructive actions are downgraded to HOLD,
                    # never converted into a close.
                    if act == "FLIP_REVERSE" and (not allow_reverse or conf < 80):
                        logger.warning("GUARDIAN FLIP_REVERSE downgraded to HOLD %s allow_reverse=%s conf=%d", sym, allow_reverse, conf)
                        d = {**d, "action": "HOLD", "reason": f"反手条件不满足(allow_reverse={allow_reverse}, conf={conf})，fail-closed 保持持有"}
                    elif act == "CLOSE_NOW" and conf < 60:
                        logger.warning("GUARDIAN CLOSE_NOW downgraded to HOLD %s conf=%d", sym, conf)
                        d = {**d, "action": "HOLD", "reason": f"平仓置信度不足({conf}<60)，fail-closed 保持持有交硬止损"}
                    elif act == "TIGHTEN_SL" and not d.get("new_stop_loss"):
                        d = {**d, "action": "HOLD", "reason": "收紧止损缺少有效 new_stop_loss，保持原止损"}
                    decisions.append(d)
                # Positions the model forgot/garbled get explicit HOLD, not silence.
                for sym in open_syms:
                    if sym not in seen:
                        decisions.append(
                            {"symbol": sym, "action": "HOLD", "confidence": 0,
                             "reason": "哨兵未给出该持仓有效决策，fail-closed 保持持有"}
                        )
        return {
            "market_pulse": str(data.get("market_pulse", "")),
            "decisions": decisions,
            "degraded": degraded,
            "model": f"{res['provider']}/{res['model']}",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "token_usage": res.get("usage", {}),
        }
