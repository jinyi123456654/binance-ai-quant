"""Deterministic hard-coded risk engine & position sizer (AI cannot override)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from backend.config import AppSettings

logger = logging.getLogger(__name__)

BREAKEVEN_FEE_BUFFER = 0.0018

# P1 confidence gate: entries below this are rejected. Engine call paths today
# (the only production callers of audit_decision):
#   1. committee chief decision -- confidence from ChiefDecisionSchema, plus
#      challenger/news/whitelist audit params and decision_source="committee"
#      stamped by TradingCommittee;
#   2. indicator-direct -- engine sets confidence=round(final_score);
#   3. guardian FLIP reverse -- confidence>=80 enforced in engine.
# Missing/None confidence on the committee path (identified by those markers)
# is rejected fail-closed. An explicit indicator-direct decision
# (indicator_direct=True or an indicator strategy name) outside the committee
# path is exempt when it carries no score, since it legitimately has a signal
# score instead of an LLM confidence. A missing confidence with NO path markers
# at all only occurs in legacy direct calls/unit fixtures -- it is flagged in
# checks but not blocked (hook: once fixtures/callers all stamp their source,
# tighten this to reject).
MIN_ENTRY_CONFIDENCE = 60

# P1 TP-distance cap for RR: TP1/TP2 reward distance counted toward RR is capped
# at this multiple of SL distance, so RR cannot be gamed by pushing TP2 (or TP1)
# arbitrarily far. The actual TP prices in the sized order are unchanged.
MAX_TP_DISTANCE_R_MULTIPLE = 5.0

# P1 per-trade margin cap in risk_based sizing (fixed_margin mode is governed by
# fixed_margin_pct + the single-trade risk hard cap instead).
MAX_MARGIN_PCT_EQUITY = 25.0

# Volatility exposure filter: vol14 = stdev of last 14 daily returns
# (completed UTC days only; callers pass completed daily closes). The latest
# vol14 is ranked against its own past-365d vol14 distribution. Needs
# 365 + 14 completed daily closes for a full window; anything less returns
# None and the filter does not reduce risk (fail-safe, logged by caller).
VOL_FILTER_WINDOW_DAYS = 365
VOL_FILTER_VOL_DAYS = 14


def vol14_percentile(daily_closes: list[float] | None) -> float | None:
    """Percentile (0-100) of latest vol14 within its past-365d distribution.

    Returns None when history is insufficient or degenerate. Never raises.
    """
    if not daily_closes:
        return None
    closes = [float(c) for c in daily_closes if c and float(c) > 0]
    need = VOL_FILTER_WINDOW_DAYS + VOL_FILTER_VOL_DAYS
    if len(closes) < need:
        return None
    closes = closes[-need:]
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    vols: list[float] = []
    for end in range(VOL_FILTER_VOL_DAYS, len(rets) + 1):
        window = rets[end - VOL_FILTER_VOL_DAYS : end]
        mean = sum(window) / len(window)
        var = sum((r - mean) ** 2 for r in window) / (len(window) - 1)
        vols.append(math.sqrt(var))
    if len(vols) < VOL_FILTER_WINDOW_DAYS:
        return None
    vols = vols[-VOL_FILTER_WINDOW_DAYS:]
    latest = vols[-1]
    rank = sum(1 for v in vols if v <= latest)
    return rank / len(vols) * 100.0


INDICATOR_STRATEGIES = frozenset(
    {
        "BOLL_EXTREME_REVERSION",
        "MACD_ZERO_CROSS",
        "MACD_ZERO_BREAKOUT",
        "MACD_ZERO_ENGINE",
        "RSI_WICK_REVERSAL",
        "RSI_EXTREME_WICK",
        "SUPERTREND_KDJ",
        "ALPHATREND_SSL_CONFLUENCE",
        "SQUEEZE_VCP_BREAKOUT",
        "HOLY_GRAIL_FIRST_PULLBACK",
        "SFP_LIQUIDITY_SWEEP",
    }
)


def compute_peak_price(
    side: str,
    entry_price: float,
    prev_peak: float | None,
    current_price: float,
) -> float:
    """Update favorable price extreme since entry (highest for LONG, lowest for SHORT)."""
    base = float(prev_peak) if (prev_peak is not None and float(prev_peak) > 0) else float(entry_price)
    if current_price <= 0:
        return base
    if str(side).upper() == "SHORT":
        return min(base, float(current_price))
    return max(base, float(current_price))


def compute_chandelier_sl(
    side: str,
    entry_price: float,
    initial_stop_loss: float,
    current_sl: float,
    peak_price: float,
    mark_price: float,
    atr15: float = 0.0,
) -> float | None:
    """Compute Chuck LeBeau Chandelier Exit SL anchored on peak_price with progressive tightening.

    Returns the candidate stop-loss when it strictly ratchets beyond current_sl while remaining
    safely away from mark_price; otherwise returns None.
    """
    if peak_price <= 0 or mark_price <= 0 or current_sl <= 0:
        return None

    side_u = str(side).upper()
    init_risk = abs(entry_price - initial_stop_loss) if initial_stop_loss > 0 else 0.0
    fav_move = (peak_price - entry_price) if side_u == "LONG" else (entry_price - peak_price)
    progressive = init_risk > 0 and fav_move >= 2.8 * init_risk

    atr_val = max(0.0, float(atr15 or 0.0))
    if progressive:
        trail_dist = max(atr_val * 1.4, peak_price * 0.008)
    else:
        trail_dist = max(atr_val * 2.2, peak_price * 0.011)

    if side_u == "LONG":
        cand_sl = peak_price - trail_dist
        if cand_sl > current_sl * 1.003 and cand_sl < mark_price * 0.996:
            return cand_sl
        return None

    cand_sl = peak_price + trail_dist
    if cand_sl < current_sl * 0.997 and cand_sl > mark_price * 1.004:
        return cand_sl
    return None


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
        btc_guard_context: dict[str, Any] | None = None,
        funding_rate_pct: float | None = None,
        symbol_cooldown_info: dict[str, Any] | None = None,
        now_utc: datetime | None = None,
        regime_context: dict[str, Any] | None = None,
        data_source: str | None = None,
        allowed_symbols: list[str] | set[str] | None = None,
        challenger_risk_level: str | None = None,
        news_macro_regime: str | None = None,
        daily_closes: list[float] | None = None,
    ) -> RiskAuditResult:
        risk = settings.risk
        trading = settings.trading
        checks: list[dict[str, Any]] = []
        now = now_utc or datetime.now(timezone.utc)

        def add_check(name: str, passed: bool, detail: str) -> bool:
            checks.append({"name": name, "passed": passed, "detail": detail})
            return passed

        action = str(decision.get("action", "HOLD")).upper().strip()
        symbol = str(decision.get("symbol", "")).upper().strip()

        if action == "HOLD":
            add_check("交易动作", True, "大总管选择观望 (HOLD)，无需下单")
            return RiskAuditResult(approved=True, checks=checks)

        if action == "CLOSE_POSITION":
            pos = next((p for p in open_positions if p["symbol"] == symbol), None)
            if not add_check("平仓校验", pos is not None, f"检查是否存在 {symbol} 持仓"):
                return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"不存在 {symbol} 持仓可平")
            assert pos is not None
            hold_mins: float | None = None
            opened_at = pos.get("opened_at")
            if opened_at:
                try:
                    opened_dt = datetime.fromisoformat(str(opened_at))
                    if opened_dt.tzinfo is None:
                        opened_dt = opened_dt.replace(tzinfo=timezone.utc)
                    hold_mins = max(0.0, (now - opened_dt).total_seconds() / 60.0)
                except Exception:
                    hold_mins = None

            ref_px = current_price if current_price > 0 else float(pos.get("mark_price") or pos.get("entry_price") or 0.0)
            entry_px = float(pos.get("entry_price") or 0.0)
            pos_side = str(pos.get("side") or "LONG").upper()
            if entry_px > 0 and ref_px > 0:
                move_pct = (
                    ((ref_px - entry_px) / entry_px * 100.0)
                    if pos_side == "LONG"
                    else ((entry_px - ref_px) / entry_px * 100.0)
                )
            else:
                move_pct = 0.0
            tp1_hit = bool(pos.get("tp1_hit"))
            conf = int(decision.get("confidence") or 0)
            btc_opp_shock = bool(
                btc_guard_context
                and (
                    (pos_side == "LONG" and btc_guard_context.get("bear_shock"))
                    or (pos_side == "SHORT" and btc_guard_context.get("bull_shock"))
                )
            )
            close_allowed = (
                (hold_mins is None)
                or (hold_mins >= 120.0)
                or (move_pct >= 1.5)
                or tp1_hit
                or (conf >= 88 and (move_pct <= -1.2 or btc_opp_shock))
            )
            if not close_allowed:
                hold_val = hold_mins if hold_mins is not None else 0.0
                add_check(
                    "防手贱早平保护",
                    False,
                    f"{symbol} 持仓仅 {hold_val:.0f}m 且处于正常波动区间({move_pct:+.2f}%)，禁止提前平仓交手续费",
                )
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=(
                        f"防手贱早平保护：{symbol} 持仓仅 {hold_val:.0f}m 且处于正常波动区间({move_pct:+.2f}%)，"
                        "禁止 AI 频繁提前平仓交手续费，请交由交易所硬止损与止盈目标处理"
                    ),
                )
            add_check("防手贱早平保护", True, "满足主动平仓条件")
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
                in_cooldown = now < cd_dt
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

        # 3. Symbol, Per-Symbol Cooldown & Concurrency Limits
        if not add_check("标的合法性", bool(symbol) and symbol.endswith("USDT"), f"标的 {symbol}"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"非法交易对 {symbol}")

        # 4.1 Candidate Pool Whitelist Guard (prevent LLM hallucinated symbols outside radar pool)
        if allowed_symbols is not None:
            wl = {str(s).upper().strip() for s in allowed_symbols if str(s).strip()}
            in_wl = symbol in wl
            if not add_check(
                "标的白名单校验",
                in_wl,
                f"{symbol} 位于本轮雷达候选池" if in_wl else f"{symbol} 不在本轮候选池白名单 {sorted(wl)} 内",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"标的越界拦截：{symbol} 不在雷达候选池白名单内，拒绝开仓",
                )

        # 4.2 Challenger EXTREME & News HIGH_RISK Code-Level Hard Veto
        if challenger_risk_level is not None:
            ch_lvl = str(challenger_risk_level).upper().strip()
            ch_ok = ch_lvl != "EXTREME"
            if not add_check(
                "挑刺员高危一票否决",
                ch_ok,
                f"挑刺员评级 {ch_lvl}" if ch_ok else "挑刺员评级 EXTREME，触发代码级一票否决禁开新仓",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason="挑刺员高危一票否决：overall_risk_level=EXTREME，禁止开仓",
                )

        if news_macro_regime is not None:
            nm_reg = str(news_macro_regime).upper().strip()
            nm_ok = nm_reg not in ("HIGH_RISK", "BLACKOUT")
            if not add_check(
                "突发新闻高危否决",
                nm_ok,
                f"新闻风控状态 {nm_reg}" if nm_ok else f"新闻风控状态 {nm_reg}，触发代码级禁开新仓",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"突发新闻高危否决：macro_regime={nm_reg}，禁止开仓",
                )

        # 2B. Fail-closed Data Source Gate: missing source = unavailable = reject.
        # Sole exception: explicit demo decision in paper mode on synthetic data.
        if True:
            src = str(data_source).strip().lower() if data_source else "unavailable"
            is_live_mode = trading.mode in ("live", "testnet")
            demo_paper = trading.mode == "paper" and bool(decision.get("demo_mode"))
            src_blocked = (src in ("unavailable", "")) or (src == "synthetic_demo" and not demo_paper) or (is_live_mode and src != "binance_fapi")
            if not add_check(
                "数据源完整性校验",
                not src_blocked,
                f"数据源 {src} 校验通过" if not src_blocked else f"数据源降级({src})，禁止开新仓",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"数据源降级禁止开仓：当前行情源为 {src}（非币安实时合约源）",
                )

        if not add_check("黑名单过滤", symbol not in {s.upper() for s in trading.symbol_blacklist}, f"{symbol} 未在黑名单"):
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=f"{symbol} 位于黑名单")

        sym_cd_active = bool((symbol_cooldown_info or {}).get("active", False)) and risk.symbol_loss_cooldown_hours > 0
        if not add_check(
            "单币止损冷静锁",
            not sym_cd_active,
            "无近期单币止损"
            if not sym_cd_active
            else f"{symbol} 刚止损，冷静锁剩余 {(symbol_cooldown_info or {}).get('remaining_minutes', 0)} 分钟",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"{symbol} 处于单币止损冷静锁（剩余 {(symbol_cooldown_info or {}).get('remaining_minutes', 0)} 分钟），防同一币种反复挨打",
            )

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

        # 3B. BTC Extreme Trend Gate & Strong Bear Impulse Altcoin Slot Limit
        side = "LONG" if action == "OPEN_LONG" else "SHORT"
        if risk.btc_trend_guard_enabled and btc_guard_context and symbol != "BTCUSDT":
            bear_shock = bool(btc_guard_context.get("bear_shock", False))
            bull_shock = bool(btc_guard_context.get("bull_shock", False))
            btc_blocked = (side == "LONG" and bear_shock) or (side == "SHORT" and bull_shock)
            btc_desc = str(btc_guard_context.get("summary", "BTC 走势正常，允许交易"))
            if not add_check("BTC 大盘极端趋势闸门", not btc_blocked, btc_desc):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"BTC 极端大盘异动禁逆势开 {side}: {btc_desc}",
                )

            if side == "LONG" and bool(btc_guard_context.get("strong_bear_impulse", False)):
                alt_long_count = sum(
                    1
                    for p in open_positions
                    if str(p.get("symbol", "")).upper() != "BTCUSDT" and str(p.get("side", "")).upper() == "LONG"
                ) + sum(
                    1
                    for o in pending_orders
                    if str(o.get("symbol", "")).upper() != "BTCUSDT" and str(o.get("side", "")).upper() == "LONG"
                )
                alt_short_count = sum(
                    1
                    for p in open_positions
                    if str(p.get("symbol", "")).upper() != "BTCUSDT" and str(p.get("side", "")).upper() == "SHORT"
                ) + sum(
                    1
                    for o in pending_orders
                    if str(o.get("symbol", "")).upper() != "BTCUSDT" and str(o.get("side", "")).upper() == "SHORT"
                )
                net_alt_long = alt_long_count - alt_short_count
                alt_slot_ok = (net_alt_long + 1) <= 1
                if not add_check(
                    "BTC 强空头山寨净多单限额",
                    alt_slot_ok,
                    f"BTC 强空头脉冲期间允许山寨净多仓 {net_alt_long + 1} <= 1 笔"
                    if alt_slot_ok
                    else f"BTC 处于强空头脉冲，当前山寨净多仓已达 {net_alt_long} 笔（多 {alt_long_count}/空 {alt_short_count}），上限 <= 1 笔",
                ):
                    return RiskAuditResult(
                        approved=False,
                        checks=checks,
                        rejection_reason=f"BTC 强空头脉冲期间限制全账户山寨净多仓 <= 1 笔（当前已有 {net_alt_long} 笔）",
                    )

        # 3C. Market Regime Gate for Automated Indicator Entries
        if regime_context:
            regime_val = str(regime_context.get("regime") or regime_context.get("market_regime") or "").upper().strip()
            selected_strat = str(decision.get("selected_strategy") or "").upper().strip()
            if regime_val == "HIGH_VOL_CHAOS" and (
                selected_strat in INDICATOR_STRATEGIES or bool(decision.get("indicator_direct"))
            ):
                add_check(
                    "行情状态机直驱门控",
                    False,
                    f"当前 1H 行情处于 HIGH_VOL_CHAOS（极端高波混沌），暂停自动化指标策略 {selected_strat} 开仓",
                )
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"HIGH_VOL_CHAOS 极端高波混沌状态禁止自动化指标策略 ({selected_strat}) 入场",
                )
            if regime_val:
                add_check(
                    "行情状态机直驱门控",
                    True,
                    f"行情状态 {regime_val} 允许执行 {selected_strat or 'STRATEGY'}",
                )

        if risk.funding_guard_enabled and funding_rate_pct is not None:
            in_settle_window = now.hour in (7, 15, 23) and now.minute >= 50
            fr = float(funding_rate_pct)
            thresh = 0.05 if in_settle_window else 0.08
            funding_blocked = (side == "LONG" and fr >= thresh) or (side == "SHORT" and fr <= -thresh)
            fr_desc = (
                f"费率 {fr:+.4f}%（{'结算前10m窗口' if in_settle_window else '常态'}，安全）"
                if not funding_blocked
                else f"费率极端拥挤 {fr:+.4f}%（{'结算前10m窗口' if in_settle_window else '超 ±0.08% 阈值'}），禁顺拥挤方向开 {side}"
            )
            if not add_check("极端费率与结算窗口避险", not funding_blocked, fr_desc):
                return RiskAuditResult(approved=False, checks=checks, rejection_reason=fr_desc)

        # 3D. Confidence gate (P1, fail-closed; after veto checks, before sizing)
        _conf_raw = decision.get("confidence")
        _is_committee_path = (
            challenger_risk_level is not None
            or news_macro_regime is not None
            or allowed_symbols is not None
            or str(decision.get("decision_source", "")).lower() == "committee"
        )
        _is_indicator_direct = bool(decision.get("indicator_direct")) or (
            str(decision.get("selected_strategy") or "").upper().strip() in INDICATOR_STRATEGIES
        )
        _conf_val: float | None
        try:
            _conf_val = float(_conf_raw) if _conf_raw is not None and _conf_raw != "" else None
            if _conf_val is not None and _conf_val != _conf_val:  # NaN
                _conf_val = None
        except (TypeError, ValueError):
            _conf_val = None
        if _conf_val is None:
            if _is_committee_path:
                add_check("信心门槛", False, "委员会路径 confidence 缺失/无效，fail-closed 拒绝开仓")
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason="委员会路径 confidence 缺失/无效，fail-closed 拒绝开仓（必须给出 >=60 的信心）",
                )
            if _is_indicator_direct:
                add_check(
                    "信心门槛",
                    True,
                    "指标直驱无 LLM confidence，显式豁免（engine 实际传入 final_score 时仍按分数门控）",
                )
            else:
                # No path markers: legacy direct call / unit fixture only; every
                # production engine path supplies confidence or committee markers.
                add_check(
                    "信心门槛",
                    True,
                    "⚠ confidence 缺失且无路径标记（旧式直接调用），未拦截；生产路径均传 confidence/委员会标记",
                )
        elif not add_check(
            "信心门槛",
            _conf_val >= MIN_ENTRY_CONFIDENCE,
            f"confidence {_conf_val:g} / 门槛 >= {MIN_ENTRY_CONFIDENCE}",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"confidence {_conf_val:g} < {MIN_ENTRY_CONFIDENCE}，拒绝开仓",
            )


        # 4. Price Geometry & Stop-Loss Distance Validation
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
        atr_1h_pct = (atr_1h / entry * 100.0) if (atr_1h > 0 and entry > 0) else 0.0
        min_sl_pct = atr_1h_pct * risk.min_sl_atr_multiple if atr_1h_pct > 0 else 0.3
        is_fixed_margin = risk.position_sizing_mode == "fixed_margin"

        # Vol percentile computed once; used by exposure filter (default off)
        # and extreme-vol leverage cap (step-wise safety ceiling only).
        vol_pct: float | None = None
        if risk.vol_exposure_filter_enabled or risk.vol_leverage_cap_enabled:
            vol_pct = vol14_percentile(daily_closes)
        effective_max_lev = float(risk.max_leverage)
        vol_cap_triggered = (
            risk.vol_leverage_cap_enabled
            and vol_pct is not None
            and vol_pct >= risk.vol_leverage_cap_percentile
        )
        if vol_cap_triggered:
            effective_max_lev = min(effective_max_lev, float(risk.vol_leverage_cap_max))
            add_check(
                "极端波动杠杆上限",
                True,
                f"vol14 处于自身365日 {vol_pct:.1f} 分位 >= {risk.vol_leverage_cap_percentile:.0f}，"
                f"杠杆上限阶梯降至 {effective_max_lev:.0f}x（机械性安全约束，防跳空穿止损，非仓位缩放）",
            )
        effective_fixed_lev = min(float(risk.fixed_leverage), float(risk.vol_leverage_cap_max)) if vol_cap_triggered else float(risk.fixed_leverage)
        if is_fixed_margin:
            # Continuous Carver volatility scaling: keep fixed margin untouched, smoothly reduce leverage when 1H ATR% > 1.9%
            if risk.volatility_auto_deleverage and atr_1h_pct > 1.9:
                scaled_lev = float(min(risk.fixed_leverage, max(3, round(risk.fixed_leverage * 1.9 / atr_1h_pct))))
                if scaled_lev < effective_fixed_lev:
                    orig_lev = effective_fixed_lev
                    effective_fixed_lev = scaled_lev
                    add_check(
                        "波动率连续自适应降杠杆",
                        True,
                        f"1H ATR={atr_1h_pct:.2f}% > 1.9%，保持 {risk.fixed_margin_pct:.0f}% 保证金不变，杠杆由 {orig_lev:.0f}x 平滑降至 {effective_fixed_lev:.0f}x 抗插针",
                    )

            # Strict rejection: never silently tighten wide SL to pass validation
            max_safe_sl_pct = min(risk.max_sl_distance_pct, round((100.0 / max(effective_fixed_lev, 1.0)) * 0.78, 2))
            sl_ok = min_sl_pct <= sl_dist_pct <= max_safe_sl_pct
            if not add_check(
                "止损宽度校验",
                sl_ok,
                f"止损距离 {sl_dist_pct:.2f}% ({effective_fixed_lev:.0f}x 安全范围 {min_sl_pct:.2f}% ~ {max_safe_sl_pct:.2f}%)",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=f"{effective_fixed_lev:.0f}x 杠杆下止损距离 {sl_dist_pct:.2f}% 超出防爆仓安全范围 ({min_sl_pct:.2f}%~{max_safe_sl_pct:.2f}%)，已直接拒绝",
                )
        else:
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

        # 5. Strict Weighted Risk-Reward Ratio Check (never silently push TP2 to force approval)
        # P1: cap each TP leg's counted reward distance at MAX_TP_DISTANCE_R_MULTIPLE
        # x SL distance. Pushing TP2 (or TP1) far away no longer inflates RR.
        risk_dist = abs(entry - sl)
        tp_cap_dist = MAX_TP_DISTANCE_R_MULTIPLE * risk_dist
        tp1_reward = min(abs(tp1 - entry), tp_cap_dist)
        tp2_reward = min(abs(tp2 - entry), tp_cap_dist)
        if abs(tp2 - entry) > tp_cap_dist or abs(tp1 - entry) > tp_cap_dist:
            add_check(
                "TP距离封顶",
                True,
                f"TP1/TP2 计入盈亏比的距离已封顶为 {MAX_TP_DISTANCE_R_MULTIPLE:g} 倍止损距离"
                f"（TP1 {abs(tp1 - entry):g}->{tp1_reward:g}, TP2 {abs(tp2 - entry):g}->{tp2_reward:g}）",
            )
        reward_dist = tp1_reward * risk.tp1_close_ratio + tp2_reward * (1.0 - risk.tp1_close_ratio)
        rr_ratio = round(reward_dist / max(risk_dist, 1e-9), 2)
        if not add_check(
            "最低盈亏比门槛",
            rr_ratio >= risk.min_rr_ratio,
            f"综合盈亏比 {rr_ratio:.2f}:1 / 要求 >= {risk.min_rr_ratio:.2f}:1",
        ):
            return RiskAuditResult(
                approved=False,
                checks=checks,
                rejection_reason=f"盈亏比不足 ({rr_ratio:.2f}:1 < {risk.min_rr_ratio:.2f}:1)，已直接拒绝",
            )

        # 6 & 7. Position Sizing & Same-Direction Correlated Risk Exposure Check
        fee_and_slip_buffer = (trading.taker_fee_rate * 2.0) + (trading.slippage_bps / 10000.0)
        effective_sl_frac = (sl_dist_pct / 100.0) + fee_and_slip_buffer

        # Volatility exposure filter (risk regulator, not alpha): latest
        # completed-day vol14 at/above its own past-365d percentile threshold
        # => scale per-trade risk down. Insufficient history => no reduction
        # (fail-safe). Factor capped at 1.0: never increases risk.
        vol_factor = 1.0
        if risk.vol_exposure_filter_enabled:
            if vol_pct is None:
                logger.warning(
                    "波动率降暴露过滤器: %s 日线历史不足 %d 根，未降暴露",
                    symbol,
                    VOL_FILTER_WINDOW_DAYS + VOL_FILTER_VOL_DAYS,
                )
                add_check(
                    "波动率降暴露过滤器",
                    True,
                    "日线历史不足，未降暴露（fail-safe）",
                )
            elif vol_pct >= risk.vol_exposure_percentile:
                vol_factor = min(1.0, float(risk.vol_exposure_risk_factor))
                logger.info(
                    "波动率降暴露过滤器触发: %s vol14分位 %.1f >= %.0f，单笔风险 x%.2f",
                    symbol,
                    vol_pct,
                    risk.vol_exposure_percentile,
                    vol_factor,
                )
                add_check(
                    "波动率降暴露过滤器",
                    True,
                    f"vol14 处于自身365日 {vol_pct:.1f} 分位 >= {risk.vol_exposure_percentile:.0f}，"
                    f"单笔风险降至 {vol_factor:.0%}（风险调节器，非 alpha）",
                )
            else:
                add_check(
                    "波动率降暴露过滤器",
                    True,
                    f"vol14 处于自身365日 {vol_pct:.1f} 分位 < {risk.vol_exposure_percentile:.0f}，不降暴露",
                )

        if is_fixed_margin:
            leverage = effective_fixed_lev
            margin_required = equity * (risk.fixed_margin_pct / 100.0) * vol_factor
            if margin_required > available_balance * 0.92:
                margin_required = available_balance * 0.90
            notional = margin_required * leverage
            projected_trade_risk_usdt = min(margin_required, notional * effective_sl_frac)
            # 5.4 Hard single-trade risk cap in fixed_margin mode (same ceiling as risk_based)
            projected_trade_risk_pct = projected_trade_risk_usdt / max(equity, 1e-9) * 100.0
            if not add_check(
                "单笔最大风险硬顶",
                projected_trade_risk_pct <= risk.risk_per_trade_pct + 0.05,
                f"预计单笔风险 {projected_trade_risk_pct:.2f}% / 硬顶 {risk.risk_per_trade_pct:.1f}%",
            ):
                return RiskAuditResult(
                    approved=False,
                    checks=checks,
                    rejection_reason=(
                        f"固定保证金单笔止损风险超限 ({projected_trade_risk_pct:.2f}% > {risk.risk_per_trade_pct:.1f}%)，已直接拒绝"
                    ),
                )
        else:
            target_risk_usdt = equity * (risk.risk_per_trade_pct / 100.0) * vol_factor
            raw_notional = target_risk_usdt / max(effective_sl_frac, 1e-6)
            max_notional_by_leverage = equity * effective_max_lev
            notional = min(raw_notional, max_notional_by_leverage)

            raw_lev = notional / max(equity * 0.25, 1.0)
            leverage = float(min(effective_max_lev, max(1.0, round(raw_lev + 0.49))))
            margin_required = notional / leverage
            # P1 per-trade margin cap: with tight SL + low max_leverage the raw
            # sizing above could demand most of equity as margin. Cap margin at
            # MAX_MARGIN_PCT_EQUITY and shrink notional (risk shrinks with it).
            margin_cap = equity * (MAX_MARGIN_PCT_EQUITY / 100.0)
            if margin_required > margin_cap:
                add_check(
                    "单笔保证金上限",
                    True,
                    f"保证金 ${margin_required:,.2f} 超过权益 {MAX_MARGIN_PCT_EQUITY:g}% 上限，"
                    f"已缩仓至 ${margin_cap:,.2f}",
                )
                margin_required = margin_cap
                notional = margin_required * leverage
            if margin_required > available_balance * 0.90:
                margin_required = available_balance * 0.85
                notional = margin_required * leverage
            projected_trade_risk_usdt = min(target_risk_usdt, notional * effective_sl_frac)

        same_dir_risk_usdt = sum(
            float(p.get("risk_usdt") or 0.0) for p in open_positions if p["side"] == side
        ) + sum(
            float(o.get("risk_usdt") or 0.0) for o in pending_orders if o["side"] == side
        )
        projected_same_dir_pct = (same_dir_risk_usdt + projected_trade_risk_usdt) / max(equity, 1e-9) * 100.0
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

        actual_risk_usdt = round(min(margin_required, notional * effective_sl_frac), 2)
        min_notional_req = 102.0 if symbol == "BTCUSDT" else (21.0 if symbol == "ETHUSDT" else 20.0)
        sizing_label = "固定本金×杠杆核算" if is_fixed_margin else "以损定仓与可用保证金"
        if not add_check(
            sizing_label,
            notional >= min_notional_req and margin_required >= 2.0 and margin_required <= available_balance,
            f"名义仓位 ${notional:,.1f} (标的门槛 >=${min_notional_req:g}) | 杠杆 {leverage:.0f}x | 投入保证金 ${margin_required:,.2f} | 止损预计风险 ${actual_risk_usdt:,.2f}",
        ):
            rej = (
                f"{symbol} 币安合约最小下单额要求 >= ${min_notional_req:g}，当前仓位仅 ${notional:,.1f}，自动跳过换币"
                if notional < min_notional_req
                else "可用保证金不足或仓位过小"
            )
            return RiskAuditResult(approved=False, checks=checks, rejection_reason=rej)

        quantity = notional / entry

        sized_order = {
            "action": action,
            "symbol": symbol,
            "side": side,
            "order_type": order_type,
            "sizing_mode": risk.position_sizing_mode,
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
            "vol14_percentile": round(vol_pct, 1) if vol_pct is not None else None,
            "vol_risk_factor": vol_factor,
        }
        return RiskAuditResult(approved=True, checks=checks, sized_order=sized_order)


risk_engine = RiskEngine()
