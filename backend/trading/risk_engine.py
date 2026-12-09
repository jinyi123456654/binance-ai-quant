"""Deterministic hard-coded risk engine & position sizer (AI cannot override)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from backend.config import AppSettings


@dataclass
class RiskAuditResult:
    approved: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    rejection_reason: str = ""
    sized_order: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "checks": self.checks,
            "rejection_reason": self.rejection_reason,
            "sized_order": self.sized_order,
        }


class RiskEngine:
    """Validates every Chief Trader instruction against hard financial guardrails."""

    def audit_decision(
        self,
        settings: AppSettings,
        decision: dict[str, Any],
        account_state: dict[str, Any],
        equity: float,
        available_balance: float,
        open_positions: list[dict[str, Any]],
        pending_orders: list[dict[str, Any]],
        current_price: float,
        atr_1h: float,
        macro_blackout: dict[str, Any] | None = None,
    ) -> RiskAuditResult:
        risk = settings.risk
        trading = settings.trading
        checks: list[dict[str, Any]] = []

        def add_check(name: str, passed: bool, detail: str) -> bool:
            checks.append({"name": name, "passed": passed, "detail": detail})
            return passed

        action = str(decision.get("action", "HOLD")).upper().strip()
        symbol = str(decision.get("symbol", "")).upper().strip()

        if action == "HOLD":
            add_check("交易动作", True, "大总管选择观望 (HOLD)，无需下单")
            return RiskAuditResult(approved=True, checks=checks)

        if action == "CLOSE_POSITION":
            has_pos = any(p["symbol"] == symbol for p in open_positions)
            if not add_check("平仓校验", has_pos, f"检查是否存在 {symbol} 持仓"):
                return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"不存在 {symbol} 持仓可平")
            return RiskAuditResult(
                approved=True,
                checks=checks,
                sized_order={"action": "CLOSE_POSITION", "symbol": symbol},
            )

        if action not in ("OPEN_LONG", "OPEN_SHORT"):
            add_check("交易动作", False, f"无效动作: {action}")
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"无法识别的动作 {action}")

        # 1. System Pause & Daily Circuit Breaker & Cooldown
        if not add_check("系统暂停开关", not trading.paused, "运行中" if not trading.paused else "系统已被手动暂停"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason="系统处于暂停状态")

        halted = account_state.get("halted_reason")
        if not add_check("风控熔断状态", not halted, "正常" if not halted else f"已熔断: {halted}"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"账户熔断中: {halted}")

        daily_start = float(account_state.get("daily_start_equity") or equity or 1.0)
        daily_dd_pct = max(0.0, (daily_start - equity) / daily_start * 100.0) if daily_start > 0 else 0.0
        if not add_check(
            "单日回撤熔断",
            daily_dd_pct < risk.daily_loss_limit_pct,
            f"今日回撤 {daily_dd_pct:.2f}% / 上限 {risk.daily_loss_limit_pct:.1f}%",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"触发单日亏损熔断 ({daily_dd_pct:.2f}% >= {risk.daily_loss_limit_pct:.1f}%)",
            )

        cooldown_until = account_state.get("cooldown_until")
        in_cooldown = False
        if cooldown_until:
            try:
                cd_dt = datetime.fromisoformat(cooldown_until)
                in_cooldown = datetime.now(timezone.utc) < cd_dt
            except Exception:
                in_cooldown = False
        if not add_check("连亏冷静期", not in_cooldown, "正常" if not in_cooldown else f"冷静期至 {cooldown_until}"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason="处于连续止损冷静期")

        # 2. Macro Blackout Guard
        blackout_active = bool((macro_blackout or {}).get("active", False)) and risk.macro_blackout_enabled
        if not add_check(
            "宏观事件静默保护",
            not blackout_active,
            "无重大宏观数据冲击" if not blackout_active else "正处于美国高危宏观数据发布窗口",
        ):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason="宏观数据静默期内禁止开新仓")

        # 3. Symbol & Duplicate / Concurrency Limits
        if not add_check("标的合法性", bool(symbol) and symbol.endswith("USDT"), f"标的 {symbol}"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"非法交易对 {symbol}")

        if not add_check("黑名单过滤", symbol not in {s.upper() for s in trading.symbol_blacklist}, f"{symbol} 未在黑名单"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"{symbol} 位于黑名单")

        already_active = any(p["symbol"] == symbol for p in open_positions) or any(
            o["symbol"] == symbol for o in pending_orders
        )
        if not add_check("单币去重", not already_active, "无重复持仓/挂单" if not already_active else f"{symbol} 已有持仓或挂单"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"{symbol} 已存在活跃持仓或挂单")

        total_slots = len(open_positions) + len(pending_orders)
        if not add_check(
            "最大同时持仓数",
            total_slots < risk.max_open_positions,
            f"当前 {total_slots} / 上限 {risk.max_open_positions}",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"已达最大同时持仓上限 ({total_slots}/{risk.max_open_positions})",
            )

        # 4. Price Geometry & Stop-Loss Distance Validation
        side = "LONG" if action == "OPEN_LONG" else "SHORT"
        order_type = str(decision.get("order_type", "LIMIT")).upper()
        if order_type not in ("MARKET", "LIMIT"):
            order_type = "LIMIT"

        entry = float(decision.get("entry_price") or current_price)
        if order_type == "MARKET" or entry <= 0:
            entry = current_price
        sl = float(decision.get("stop_loss") or 0.0)
        tp1 = float(decision.get("take_profit_1") or 0.0)
        tp2 = float(decision.get("take_profit_2") or 0.0)

        if side == "LONG":
            geo_ok = sl > 0 and sl < entry < tp1 and (tp2 >= tp1 if tp2 > 0 else True)
            if tp2 <= tp1:
                tp2 = tp1
        else:
            geo_ok = sl > 0 and sl > entry > tp1 > 0 and (tp2 <= tp1 if tp2 > 0 else True)
            if tp2 <= 0 or tp2 >= tp1:
                tp2 = tp1

        if not add_check(
            "价格结构几何校验",
            geo_ok,
            f"{side} Entry={entry:g}, SL={sl:g}, TP1={tp1:g}, TP2={tp2:g}",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"点位逻辑错误: {side} 要求止损/入场/止盈严格有序",
            )

        # Prevent limit price absurdly far from market (>6%)
        entry_drift_pct = abs(entry - current_price) / max(current_price, 1e-9) * 100.0
        if not add_check(
            "挂单偏离现价校验",
            entry_drift_pct <= 6.0,
            f"入场价偏离现价 {entry_drift_pct:.2f}% (上限 6.0%)",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"挂单价偏离现价过远 ({entry_drift_pct:.2f}%)",
            )

        sl_dist_pct = abs(entry - sl) / entry * 100.0
        min_sl_pct = (atr_1h / entry * 100.0) * risk.min_sl_atr_multiple if atr_1h > 0 else 0.3
        sl_ok = min_sl_pct <= sl_dist_pct <= risk.max_sl_distance_pct
        if not add_check(
            "止损宽度校验",
            sl_ok,
            f"止损距离 {sl_dist_pct:.2f}% (允许范围 {min_sl_pct:.2f}% ~ {risk.max_sl_distance_pct:.1f}%)",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"止损距离 {sl_dist_pct:.2f}% 超出合理范围 ({min_sl_pct:.2f}%~{risk.max_sl_distance_pct:.1f}%)",
            )

        # 5. Weighted Risk-Reward Ratio Check
        weighted_tp = tp1 * risk.tp1_close_ratio + tp2 * (1.0 - risk.tp1_close_ratio)
        reward_dist = abs(weighted_tp - entry)
        risk_dist = abs(entry - sl)
        rr_ratio = round(reward_dist / max(risk_dist, 1e-9), 2)
        if not add_check(
            "最低盈亏比门槛",
            rr_ratio >= risk.min_rr_ratio,
            f"综合盈亏比 {rr_ratio:.2f}:1 / 要求 >= {risk.min_rr_ratio:.2f}:1",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"盈亏比不足 ({rr_ratio:.2f}:1 < {risk.min_rr_ratio:.2f}:1)",
            )

        # 6. Same-Direction Correlated Risk Exposure Check
        same_dir_risk_usdt = sum(
            float(p.get("risk_usdt") or 0.0) for p in open_positions if p["side"] == side
        ) + sum(
            float(o.get("risk_usdt") or 0.0) for o in pending_orders if o["side"] == side
        )
        target_risk_usdt = equity * (risk.risk_per_trade_pct / 100.0)
        projected_same_dir_pct = (same_dir_risk_usdt + target_risk_usdt) / max(equity, 1e-9) * 100.0
        if not add_check(
            "同方向总风险敞口",
            projected_same_dir_pct <= risk.max_same_dir_risk_pct + 0.05,
            f"预计 {side} 总风险 {projected_same_dir_pct:.2f}% / 上限 {risk.max_same_dir_risk_pct:.1f}%",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"同方向风险敞口超限 ({projected_same_dir_pct:.2f}% > {risk.max_same_dir_risk_pct:.1f}%)",
            )

        # 7. Position Sizing by Risk (以损定仓)
        fee_and_slip_buffer = (trading.taker_fee_rate * 2.0) + (trading.slippage_bps / 10000.0)
        effective_sl_frac = (sl_dist_pct / 100.0) + fee_and_slip_buffer
        raw_notional = target_risk_usdt / max(effective_sl_frac, 1e-6)

        # Cap by max_leverage and available balance
        max_notional_by_leverage = equity * risk.max_leverage
        # Reserve margin safely: allocate at most 45% of available balance per position at selected leverage
        notional = min(raw_notional, max_notional_by_leverage)

        # Choose isolated leverage cleanly (min integer >= needed to keep margin <= 35% equity, capped at max_leverage)
        raw_lev = notional / max(equity * 0.25, 1.0)
        leverage = float(min(risk.max_leverage, max(1.0, round(raw_lev + 0.49))))
        margin_required = notional / leverage

        if margin_required > available_balance * 0.90:
            margin_required = available_balance * 0.85
            notional = margin_required * leverage

        if not add_check(
            "以损定仓与可用保证金",
            notional >= 20.0 and margin_required <= available_balance,
            f"名义仓位 ${notional:,.1f} | 杠杆 {leverage:.0f}x | 占用保证金 ${margin_required:,.1f} | 预计最大风险 ${target_risk_usdt:,.1f}",
        ):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason="可用保证金不足或仓位过小")

        quantity = notional / entry
        actual_risk_usdt = round(notional * effective_sl_frac, 2)

        sized_order = {
            "action": action,
            "symbol": symbol,
            "side": side,
            "order_type": order_type,
            "strategy": str(decision.get("selected_strategy", "TREND_PULLBACK")),
            "regime": str(decision.get("market_regime", "RANGING")),
            "entry_price": entry,
            "stop_loss": sl,
            "tp1_price": tp1,
            "tp2_price": tp2,
            "quantity": round(quantity, 6),
            "notional_usdt": round(notional, 2),
            "margin_usdt": round(margin_required, 2),
            "leverage": leverage,
            "risk_usdt": actual_risk_usdt,
            "rr_ratio": rr_ratio,
        }
        return RiskAuditResult(approved=True, checks=checks, sized_order=sized_order)


risk_engine = RiskEngine()
