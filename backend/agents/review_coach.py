"""AI Post-Trade Deep Review Coach — converts every closed trade into actionable Reflexion rules for the Chief Trader."""

from __future__ import annotations

import inspect
import json
import logging
from datetime import datetime, timezone
from typing import Any

from backend.agents.llm_client import UnifiedLLMClient, llm_client
from backend.agents.schemas import ReviewCoachSchema
from backend.config import AppSettings
from backend.market.binance_data import BinanceMarketClient
from backend.market.indicators import summarize_timeframe

logger = logging.getLogger(__name__)

REVIEW_COACH_SYSTEM = """你是顶级加密永续合约私募基金的【AI 战后深度复盘教练 (Post-Trade Review Coach)】。
每当一笔交易平仓结束，你的职责是对照【当初开单理由 + 风险挑刺员当时的警告 + 实际入场/止损/止盈点位 + peak_price + 持仓时长 + 最终盈亏 + 平仓后最新 15m 走势（含 KER/CHOP/Regime/CVD）】，做一次冷酷、客观、不甩锅的深度复盘，并提炼出一条**可直接指导下一笔交易的量化铁律**写进大总管的长期错题本！

复盘重点检查清单：
1. 若亏损：
   - 是否违背了 `KER/CHOP` Regime 体制（如在 `CHOP > 60` 混沌震荡市追突破，或在 `Squeeze Release` / 单边 BandWalk 中逆势摸顶抄底）？
   - 是否属于「止损过窄（`< 1.2 * ATR15`）或未破结构前过早移保本，被插针洗掉后原方向飞走」？
   - 是否逆 **OI 四象限 / CVD 背离 / 主动买盘订单流** 做单（如价涨 OI 降的空头回补假涨追高），或逆 BTC 大盘脉冲强硬开山寨逆势单？
   - 是否在高杠杆下选了波动过大的山寨币、或无视当时风险挑刺员的警告，还是拖成横盘磨费率僵尸单未触发时间止损？
2. 若盈利：是「Regime 与结构位置精准」、「TP1 移保本+Chandelier 追踪有效锁盈」，还是「过早平仓卖飞了大波段」？
3. 给大总管的铁律必须**具体、可执行、带量化判断条件**（禁止写"注意控制风险/保持耐心"这类废话！要写类似"1H CHOP>60 或 KER<0.22 时禁止追突破；15m 止损不得窄于 1.2x ATR15"）。

严格只输出 JSON 对象：
{
  "root_cause": "一句话核心归因（<=35字）",
  "what_worked": "做对了什么（<=30字，全错则写无明显亮点）",
  "mistake_or_risk": "核心失误或暴露的风险（<=40字）",
  "actionable_rule": "给大总管的下次避坑/复用铁律（具体可执行，<=65字）",
  "tags": ["标签1", "标签2"]
}"""


def _calc_hold_minutes(opened_at: str | None, closed_at: str | None) -> float:
    if not opened_at:
        return 0.0
    try:
        t0 = datetime.fromisoformat(opened_at)
        t1 = datetime.fromisoformat(closed_at) if closed_at else datetime.now(timezone.utc)
        return max(0.0, round((t1 - t0).total_seconds() / 60.0, 1))
    except Exception:
        return 0.0


def _format_duration(mins: float) -> str:
    if mins <= 0:
        return "<1m"
    if mins < 60:
        return f"{mins:.0f}分钟"
    return f"{mins / 60.0:.1f}小时"


class PostTradeCoach:
    """Produces structured post-mortem lessons after every closed position."""

    def __init__(
        self,
        market: BinanceMarketClient,
        client: UnifiedLLMClient = llm_client,
    ) -> None:
        self.market = market
        self.client = client

    def has_any_llm_key(self, settings: AppSettings) -> bool:
        llm = settings.llm
        return bool(llm.gemini_api_key or llm.deepseek_api_key or llm.openrouter_api_key)

    async def review_closed_position(
        self,
        settings: AppSettings,
        pos: dict[str, Any],
        original_session: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a fast post-trade LLM review and return formatted lesson summary + structured fields."""
        sym = pos["symbol"]
        side = pos["side"]
        entry = float(pos.get("entry_price") or 0.0)
        exit_px = float(pos.get("mark_price") or entry)
        lev = max(float(pos.get("leverage") or 1.0), 1.0)
        margin = max(float(pos.get("margin_usdt") or 1.0), 1.0)
        pnl = float(pos.get("realized_pnl") or 0.0) - float(pos.get("funding_paid") or 0.0)
        roi_pct = round(pnl / margin * 100.0, 1)
        move_pct = round(
            ((exit_px - entry) / entry * 100.0) if side == "LONG" else ((entry - exit_px) / entry * 100.0),
            2,
        ) if entry > 0 else 0.0
        hold_mins = _calc_hold_minutes(pos.get("opened_at"), pos.get("closed_at"))
        outcome_cn = "盈利" if pnl > 0.2 else ("保本" if pnl >= -0.2 else "亏损")

        # Best-effort fetch current 15m market snapshot + BTC context
        post_market: dict[str, Any] = {}
        try:
            df15 = await self.market.get_klines(sym, "15m", 60)
            btc15 = await self.market.get_klines("BTCUSDT", "15m", 60)
            post_market = {
                "symbol_15m": summarize_timeframe(df15, "15m"),
                "btc_15m": summarize_timeframe(btc15, "15m"),
            }
        except Exception as exc:
            logger.debug("Post-trade market snapshot skipped for %s: %s", sym, exc)

        orig_thesis = {}
        if original_session:
            chief = original_session.get("chief_decision") or {}
            challenger = original_session.get("challenger_report") or {}
            orig_thesis = {
                "original_reasoning": str(chief.get("reasoning", ""))[:260],
                "original_confidence": chief.get("confidence"),
                "challenger_risk_level": challenger.get("overall_risk_level"),
                "challenger_warning": str(challenger.get("recommended_caution", ""))[:160],
            }

        payload = {
            "trade_record": {
                "symbol": sym,
                "side": side,
                "strategy": pos.get("strategy"),
                "regime": pos.get("regime"),
                "leverage": lev,
                "entry_price": entry,
                "exit_price": exit_px,
                "peak_price": float(pos.get("peak_price") or entry),
                "initial_stop_loss": float(pos.get("initial_stop_loss") or pos.get("stop_loss") or 0.0),
                "final_stop_loss": float(pos.get("stop_loss") or 0.0),
                "tp1_price": float(pos.get("tp1_price") or 0.0),
                "tp2_price": float(pos.get("tp2_price") or 0.0),
                "tp1_hit": bool(pos.get("tp1_hit")),
                "breakeven_moved": bool(pos.get("breakeven_moved")),
                "hold_minutes": round(hold_mins, 1),
                "hold_duration": _format_duration(hold_mins),
                "price_move_pct": move_pct,
                "margin_roi_pct": roi_pct,
                "net_pnl_usdt": round(pnl, 2),
                "close_reason": pos.get("close_reason", ""),
            },
            "original_entry_thesis": orig_thesis,
            "post_exit_market_snapshot": post_market,
        }

        route = settings.llm.routes.get("risk_challenger") or settings.llm.routes["chief_trader"]
        user_prompt = json.dumps(payload, ensure_ascii=False, indent=2)
        # Pass schema/role/budget when the client supports them (real client does;
        # legacy test doubles with a 4-arg call_json keep working -- output is
        # still schema-validated below either way).
        call_kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(self.client.call_json).parameters
            if "response_schema" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                call_kwargs = {
                    "response_schema": ReviewCoachSchema,
                    "role": "review_coach",
                    "daily_token_budget": settings.trading.daily_token_budget,
                }
        except (TypeError, ValueError):
            call_kwargs = {}
        res = await self.client.call_json(
            settings.llm, route, REVIEW_COACH_SYSTEM, user_prompt, **call_kwargs
        )
        raw_data = res["data"] if isinstance(res.get("data"), dict) else {}

        # P1 fail-closed: degraded/parse_error/schema-invalid output, or an empty
        # actionable_rule, must NOT inject any rule into lesson memory. The old
        # code fabricated a default rule ("坚持顺势...") on garbage -- removed.
        degraded = bool(raw_data.get("degraded") or raw_data.get("parse_error"))
        data: dict[str, Any] = {}
        if not degraded:
            try:
                data = ReviewCoachSchema.model_validate(raw_data).model_dump()
            except Exception as exc:
                logger.error("REVIEW COACH SCHEMA INVALID (%s) -- no rule will be injected", exc)
                degraded = True
        if degraded or not str(data.get("actionable_rule", "")).strip():
            logger.error(
                "REVIEW COACH DEGRADED for %s -- skipping lesson rule injection (skip_lesson_update=True)", sym
            )
            return {
                "summary": (
                    f"【AI复盘降级·未生成铁律】{sym} {side} {lev:.0f}x"
                    f"（持仓{_format_duration(hold_mins)}，ROI {roi_pct:+.1f}%，{pnl:+.2f} USDT）"
                    "｜模型输出解析失败，已 fail-closed 跳过复盘铁律注入，保留原记录"
                ),
                "data": {**raw_data, "degraded": True, "actionable_rule": ""},
                "degraded": True,
                # Hook for engine owner: honour this flag and do NOT overwrite the
                # stored lesson with the degraded summary above.
                "skip_lesson_update": True,
                "model": f"{res['provider']}/{res['model']}",
                "token_usage": res.get("usage", {}),
            }
        root_cause = str(data.get("root_cause", "")).strip() or "盘面结构演变"
        mistake = str(data.get("mistake_or_risk", "")).strip()
        rule = str(data.get("actionable_rule", "")).strip()
        tags = data.get("tags") if isinstance(data.get("tags"), list) else []
        tag_str = f" [{'/'.join(str(t) for t in tags[:3])}]" if tags else ""

        summary = (
            f"【AI深度复盘·单笔标注参考·{outcome_cn}{tag_str}】{sym} {side} {lev:.0f}x"
            f"（持仓{_format_duration(hold_mins)}，ROI {roi_pct:+.1f}%，{pnl:+.2f} USDT）"
            f"｜归因：{root_cause}"
            f"{f'｜隐患：{mistake}' if mistake else ''}"
            f"｜下轮铁律(待多样本验证)：{rule}"
        )
        return {
            "summary": summary,
            "data": data,
            "degraded": False,
            "skip_lesson_update": False,
            "model": f"{res['provider']}/{res['model']}",
            "token_usage": res.get("usage", {}),
        }
