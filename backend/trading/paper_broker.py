"""High-fidelity simulated Binance USD-M Futures broker for Paper Trading."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.config import AppSettings
from backend.database import Database, utc_now_iso
from backend.trading.risk_engine import BREAKEVEN_FEE_BUFFER, compute_chandelier_sl, compute_peak_price

logger = logging.getLogger(__name__)


def _round_px(val: float) -> float:
    return round(val, 6) if abs(val) >= 0.01 else round(val, 8)


class PaperBroker:
    """Simulates perpetual futures execution: Market/Limit fills, fees, slippage, SL, TP1 partial + breakeven, TP2, funding."""

    def __init__(self, database: Database) -> None:
        self.db = database
        self._last_funding_slot: str = ""

    async def get_account_summary(self, settings: AppSettings) -> dict[str, Any]:
        acc = await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
        open_pos = await self.db.get_open_positions("paper")
        pending = await self.db.get_pending_orders("paper")

        unrealized = sum(float(p["unrealized_pnl"]) for p in open_pos)
        used_margin = sum(float(p["margin_usdt"]) for p in open_pos) + sum(float(o["margin_usdt"]) for o in pending)
        wallet = float(acc["wallet_balance"])
        equity = wallet + unrealized
        # 5.5 Deduct floating unrealized loss from available balance
        available = max(0.0, wallet - used_margin + min(0.0, unrealized))

        # Roll daily start equity at UTC midnight
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if acc.get("daily_start_date") != today:
            acc = await self.db.update_account(
                "paper",
                daily_start_equity=equity,
                daily_start_date=today,
                halted_reason=None,
            )

        daily_start = float(acc["daily_start_equity"] or equity or 1.0)
        daily_pnl = equity - daily_start
        daily_pnl_pct = (daily_pnl / daily_start * 100.0) if daily_start > 0 else 0.0
        total_pnl = equity - float(acc["initial_balance"])
        total_pnl_pct = (total_pnl / float(acc["initial_balance"]) * 100.0) if acc["initial_balance"] > 0 else 0.0

        return {
            "mode": "paper",
            "wallet_balance": round(wallet, 2),
            "initial_balance": round(float(acc["initial_balance"]), 2),
            "unrealized_pnl": round(unrealized, 2),
            "equity": round(equity, 2),
            "used_margin": round(used_margin, 2),
            "available_balance": round(available, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "consecutive_losses": int(acc.get("consecutive_losses", 0)),
            "cooldown_until": acc.get("cooldown_until"),
            "halted_reason": acc.get("halted_reason"),
            "daily_start_equity": round(daily_start, 2),
        }

    async def execute_order(
        self,
        settings: AppSettings,
        sized_order: dict[str, Any],
        current_price: float,
        decision_id: int | None = None,
    ) -> dict[str, Any]:
        action = sized_order["action"]
        symbol = sized_order["symbol"]

        if action == "CLOSE_POSITION":
            open_pos = await self.db.get_open_positions("paper")
            target = next((p for p in open_pos if p["symbol"] == symbol), None)
            if not target:
                return {"status": "ignored", "summary": f"无 {symbol} 模拟持仓"}
            return await self.close_position(settings, target["id"], current_price, reason="AI大总管主动平仓")

        order_type = sized_order["order_type"]
        side = sized_order["side"]
        entry = float(sized_order["entry_price"])

        # Immediate fill if MARKET or LIMIT already marketable
        marketable = (
            order_type == "MARKET"
            or (side == "LONG" and current_price <= entry)
            or (side == "SHORT" and current_price >= entry)
        )
        if marketable:
            slip = settings.trading.slippage_bps / 10000.0
            fill_price = current_price * (1.0 + slip) if side == "LONG" else current_price * (1.0 - slip)
            fee_rate = settings.trading.taker_fee_rate if order_type == "MARKET" else settings.trading.maker_fee_rate
            return await self._open_filled_position(settings, sized_order, fill_price, fee_rate, decision_id)

        # Otherwise place resting limit order with expiry
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=settings.trading.limit_order_expiry_hours)
        order_id = await self.db.create_pending_order(
            {
                "mode": "paper",
                "symbol": symbol,
                "side": side,
                "strategy": sized_order["strategy"],
                "regime": sized_order["regime"],
                "order_type": "LIMIT",
                "status": "PENDING",
                "limit_price": entry,
                "quantity": sized_order["quantity"],
                "notional_usdt": sized_order["notional_usdt"],
                "margin_usdt": sized_order["margin_usdt"],
                "leverage": sized_order["leverage"],
                "stop_loss": sized_order["stop_loss"],
                "tp1_price": sized_order["tp1_price"],
                "tp2_price": sized_order["tp2_price"],
                "risk_usdt": sized_order["risk_usdt"],
                "rr_ratio": sized_order["rr_ratio"],
                "decision_id": decision_id,
                "created_at": now.isoformat(),
                "expires_at": expires.isoformat(),
                "updated_at": now.isoformat(),
            }
        )
        return {
            "status": "pending_limit",
            "order_id": order_id,
            "summary": f"已挂 {symbol} {side} 限价单 @ {entry:g}（{settings.trading.limit_order_expiry_hours}h 超时自动撤单）",
        }

    async def _open_filled_position(
        self,
        settings: AppSettings,
        order: dict[str, Any],
        fill_price: float,
        fee_rate: float,
        decision_id: int | None,
    ) -> dict[str, Any]:
        notional = float(order["notional_usdt"])
        qty = round(notional / fill_price, 6)
        open_fee = round(notional * fee_rate, 4)

        await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
        await self.db.adjust_wallet_balance("paper", -open_fee)

        pos_id = await self.db.create_position(
            {
                "mode": "paper",
                "symbol": order["symbol"],
                "side": order["side"],
                "strategy": order["strategy"],
                "regime": order["regime"],
                "status": "OPEN",
                "entry_price": round(fill_price, 6),
                "mark_price": round(fill_price, 6),
                "peak_price": _round_px(fill_price),
                "quantity": qty,
                "remaining_qty": qty,
                "notional_usdt": round(notional, 2),
                "margin_usdt": round(float(order["margin_usdt"]), 2),
                "leverage": float(order["leverage"]),
                "stop_loss": float(order["stop_loss"]),
                "initial_stop_loss": float(order["stop_loss"]),
                "tp1_price": float(order["tp1_price"]),
                "tp2_price": float(order["tp2_price"]),
                "tp1_hit": 0,
                "breakeven_moved": 0,
                # Net of all execution fees. Funding is tracked separately.
                "realized_pnl": -open_fee,
                "unrealized_pnl": 0.0,
                "fees_paid": open_fee,
                "funding_paid": 0.0,
                "risk_usdt": float(order["risk_usdt"]),
                "rr_ratio": float(order["rr_ratio"]),
                "decision_id": decision_id,
                "opened_at": utc_now_iso(),
            }
        )
        return {
            "status": "filled",
            "position_id": pos_id,
            "fill_price": round(fill_price, 6),
            "fee": open_fee,
            "summary": (
                f"模拟开仓成交: {order['symbol']} {order['side']} {order['leverage']:.0f}x "
                f"@ {fill_price:g} | SL {order['stop_loss']:g} | TP1 {order['tp1_price']:g} | TP2 {order['tp2_price']:g}"
            ),
        }

    async def process_market_ticks(
        self,
        settings: AppSettings,
        prices: dict[str, float],
        funding_rates: dict[str, float] | None = None,
        atr_15m_map: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Update mark prices, fill/expire pending limit orders, and enforce SL / TP1(+breakeven) / TP2."""
        events: list[dict[str, Any]] = []
        now = datetime.now(timezone.utc)

        # 1. Check pending limit orders
        pending_orders = await self.db.get_pending_orders("paper")
        for order in pending_orders:
            sym = order["symbol"]
            px = prices.get(sym)
            try:
                exp_dt = datetime.fromisoformat(order["expires_at"])
            except Exception:
                exp_dt = now + timedelta(hours=1)
            if now >= exp_dt:
                await self.db.update_pending_order(order["id"], status="EXPIRED")
                events.append({"type": "order_expired", "symbol": sym, "message": f"{sym} 限价挂单超时已自动撤销"})
                continue
            if px is None:
                continue
            lim_px = float(order["limit_price"])
            tp1_px = float(order["tp1_price"])
            runaway = False
            if lim_px > 0 and tp1_px > 0:
                if order["side"] == "LONG" and tp1_px > lim_px:
                    runaway = px >= lim_px + (tp1_px - lim_px) * 0.80
                elif order["side"] == "SHORT" and tp1_px < lim_px:
                    runaway = px <= lim_px - (lim_px - tp1_px) * 0.80
            if runaway:
                await self.db.update_pending_order(order["id"], status="EXPIRED")
                events.append(
                    {
                        "type": "order_runaway_cancelled",
                        "symbol": sym,
                        "message": f"{sym} 行情已踏空冲至 {px:g}（逼近 TP1={tp1_px:g}），自动撤单防止高位回调接飞刀",
                    }
                )
                continue
            hit = (order["side"] == "LONG" and px <= order["limit_price"]) or (
                order["side"] == "SHORT" and px >= order["limit_price"]
            )
            if hit:
                await self.db.update_pending_order(order["id"], status="FILLED")
                res = await self._open_filled_position(
                    settings,
                    order,
                    fill_price=float(order["limit_price"]),
                    fee_rate=settings.trading.maker_fee_rate,
                    decision_id=order.get("decision_id"),
                )
                events.append({"type": "order_filled", "symbol": sym, "message": res["summary"], "detail": res})

        # 2. Check open positions
        open_positions = await self.db.get_open_positions("paper")
        funding_slot = f"{now.strftime('%Y-%m-%d')}-{now.hour // 8}" if now.hour in (0, 8, 16) and now.minute < 5 else ""
        apply_funding = bool(funding_slot and funding_slot != self._last_funding_slot)
        if apply_funding:
            self._last_funding_slot = funding_slot

        for pos in open_positions:
            sym = pos["symbol"]
            px = prices.get(sym)
            if px is None or px <= 0:
                continue

            side = pos["side"]
            entry = float(pos["entry_price"])
            rem_qty = float(pos["remaining_qty"])
            sl = float(pos["stop_loss"])
            tp1 = float(pos["tp1_price"])
            tp2 = float(pos["tp2_price"])
            peak_price = compute_peak_price(side, entry, pos.get("peak_price"), px)
            peak_rounded = _round_px(peak_price)

            # Optional 8h funding fee settlement
            if apply_funding and funding_rates and sym in funding_rates:
                fr = float(funding_rates[sym])
                # Positive funding: LONG pays SHORT
                notional_now = rem_qty * px
                funding_cost = notional_now * fr if side == "LONG" else -notional_now * fr
                await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
                await self.db.adjust_wallet_balance("paper", -funding_cost)
                await self.db.update_position(pos["id"], funding_paid=round(float(pos["funding_paid"]) + funding_cost, 4))

            # 5.5 Isolated liquidation simulation before SL/TP check
            lev_pos = max(float(pos.get("leverage") or 1.0), 1.0)
            liq_dist = 0.90 / lev_pos
            liq_px = entry * (1.0 - liq_dist) if side == "LONG" else entry * (1.0 + liq_dist)
            liq_hit = (side == "LONG" and px <= liq_px) or (side == "SHORT" and px >= liq_px)
            if liq_hit:
                res = await self.close_position(settings, pos["id"], liq_px, reason="模拟逐仓强平(Liquidation)")
                events.append({"type": "position_closed", "symbol": sym, "message": res["summary"], "detail": res})
                continue

            # Check Stop Loss first (conservative priority with gap-through slippage)
            sl_hit = (side == "LONG" and px <= sl) or (side == "SHORT" and px >= sl)
            if sl_hit:
                slip = settings.trading.slippage_bps / 10000.0
                gap_base = min(sl, px) if side == "LONG" else max(sl, px)
                exit_px = gap_base * (1.0 - slip) if side == "LONG" else gap_base * (1.0 + slip)
                reason = "保本止损触发" if pos["breakeven_moved"] else "硬止损触发(SL)"
                res = await self.close_position(settings, pos["id"], exit_px, reason=reason)
                events.append({"type": "position_closed", "symbol": sym, "message": res["summary"], "detail": res})
                continue

            # Check TP2 (Full exit)
            tp2_hit = (side == "LONG" and px >= tp2) or (side == "SHORT" and px <= tp2)
            if tp2_hit:
                res = await self.close_position(settings, pos["id"], tp2, reason="第二目标止盈(TP2)")
                events.append({"type": "position_closed", "symbol": sym, "message": res["summary"], "detail": res})
                continue

            # Check TP1 (Partial close + Auto Breakeven SL)
            tp1_hit = (not pos["tp1_hit"]) and (
                (side == "LONG" and px >= tp1) or (side == "SHORT" and px <= tp1)
            )
            if tp1_hit:
                ratio = settings.risk.tp1_close_ratio
                close_qty = round(rem_qty * ratio, 6)
                left_qty = round(rem_qty - close_qty, 6)
                gross = (tp1 - entry) * close_qty if side == "LONG" else (entry - tp1) * close_qty
                close_fee = round(close_qty * tp1 * settings.trading.taker_fee_rate, 4)
                net_partial = gross - close_fee

                await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
                await self.db.adjust_wallet_balance("paper", net_partial)

                new_sl = sl
                be_moved = 0
                if settings.risk.auto_breakeven_after_tp1:
                    be_raw = entry * (1.0 + BREAKEVEN_FEE_BUFFER) if side == "LONG" else entry * (1.0 - BREAKEVEN_FEE_BUFFER)
                    be_sl = _round_px(be_raw)
                    if side == "LONG" and be_sl <= entry:
                        be_sl = entry + 1e-8
                    elif side == "SHORT" and be_sl >= entry:
                        be_sl = max(1e-8, entry - 1e-8)
                    new_sl = max(sl, be_sl) if side == "LONG" else min(sl, be_sl)
                    be_moved = 1

                new_margin = round(float(pos["margin_usdt"]) * (1.0 - ratio), 2)
                new_notional = round(left_qty * entry, 2)
                unreal = (px - entry) * left_qty if side == "LONG" else (entry - px) * left_qty

                await self.db.update_position(
                    pos["id"],
                    remaining_qty=left_qty,
                    margin_usdt=new_margin,
                    notional_usdt=new_notional,
                    tp1_hit=1,
                    breakeven_moved=be_moved,
                    stop_loss=new_sl,
                    mark_price=round(px, 6),
                    peak_price=peak_rounded,
                    realized_pnl=round(float(pos["realized_pnl"]) + net_partial, 4),
                    unrealized_pnl=round(unreal, 4),
                    fees_paid=round(float(pos["fees_paid"]) + close_fee, 4),
                )
                msg = f"{sym} 触及 TP1({tp1:g})！已自动止盈 {int(ratio*100)}% 仓位 (+${net_partial:.2f})，剩余仓位止损已移至保本位 {new_sl:g}"
                events.append({"type": "tp1_partial", "symbol": sym, "message": msg})
                continue

            # Post-TP1 Chuck LeBeau Chandelier Exit Trailing Stop (anchored on peak_price)
            if pos["tp1_hit"] and settings.risk.trailing_stop_after_tp1 and px > 0:
                atr15 = float((atr_15m_map or {}).get(sym) or 0.0)
                init_sl = float(pos.get("initial_stop_loss") or sl)
                cand_sl = compute_chandelier_sl(side, entry, init_sl, sl, peak_price, px, atr15)
                if cand_sl is not None:
                    new_trail_sl = _round_px(cand_sl)
                    valid_trail = (
                        (side == "LONG" and new_trail_sl > sl and new_trail_sl < px * 0.996)
                        or (side == "SHORT" and new_trail_sl < sl and new_trail_sl > px * 1.004)
                    )
                    if valid_trail:
                        unreal = (px - entry) * rem_qty if side == "LONG" else (entry - px) * rem_qty
                        await self.db.update_position(
                            pos["id"],
                            stop_loss=new_trail_sl,
                            mark_price=round(px, 6),
                            peak_price=peak_rounded,
                            unrealized_pnl=round(unreal, 4),
                        )
                        events.append(
                            {
                                "type": "trailing_stop_moved",
                                "symbol": sym,
                                "message": f"{sym} TP1 后 Chandelier 移动追踪止盈推进：硬止损已步进至 {new_trail_sl:g}（极值 {peak_rounded:g}）锁住波段利润",
                            }
                        )
                        continue

            # Regular mark-to-market update
            unreal = (px - entry) * rem_qty if side == "LONG" else (entry - px) * rem_qty
            await self.db.update_position(
                pos["id"],
                mark_price=round(px, 6),
                peak_price=peak_rounded,
                unrealized_pnl=round(unreal, 4),
            )

        return events

    async def close_position(
        self, settings: AppSettings, position_id: int, exit_price: float, reason: str = "手动平仓"
    ) -> dict[str, Any]:
        pos = await self.db.get_position(position_id)
        if not pos or pos["status"] != "OPEN":
            return {"status": "ignored", "summary": "持仓不存在或已平仓"}

        side = pos["side"]
        entry = float(pos["entry_price"])
        rem_qty = float(pos["remaining_qty"])
        gross = (exit_price - entry) * rem_qty if side == "LONG" else (entry - exit_price) * rem_qty
        close_fee = round(rem_qty * exit_price * settings.trading.taker_fee_rate, 4)
        net_close = gross - close_fee
        total_realized = round(float(pos["realized_pnl"]) + net_close, 4)
        total_fees = round(float(pos["fees_paid"]) + close_fee, 4)

        acc = await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
        new_wallet = await self.db.adjust_wallet_balance("paper", net_close)

        peak_px = compute_peak_price(side, entry, pos.get("peak_price"), exit_price)
        await self.db.update_position(
            position_id,
            status="CLOSED",
            mark_price=round(exit_price, 6),
            peak_price=_round_px(peak_px),
            remaining_qty=0.0,
            realized_pnl=total_realized,
            unrealized_pnl=0.0,
            fees_paid=total_fees,
            close_reason=reason,
            closed_at=utc_now_iso(),
        )

        # Update consecutive loss counter, cooldown & daily circuit breaker
        net_after_all = total_realized - float(pos["funding_paid"])
        consec = int(acc.get("consecutive_losses", 0))
        cooldown_until = acc.get("cooldown_until")
        halted_reason = acc.get("halted_reason")

        if net_after_all < 0 and not pos["breakeven_moved"]:
            consec += 1
            if consec >= settings.risk.max_consecutive_losses:
                cooldown_until = (datetime.now(timezone.utc) + timedelta(hours=settings.risk.cooldown_hours)).isoformat()
        elif net_after_all > 0:
            consec = 0
            cooldown_until = None

        daily_start = float(acc.get("daily_start_equity") or new_wallet or 1.0)
        daily_dd_pct = max(0.0, (daily_start - new_wallet) / daily_start * 100.0) if daily_start > 0 else 0.0
        if daily_dd_pct >= settings.risk.daily_loss_limit_pct:
            halted_reason = f"单日亏损达到 {daily_dd_pct:.2f}%，触发 {settings.risk.daily_loss_limit_pct:.1f}% 熔断"

        await self.db.update_account(
            "paper",
            consecutive_losses=consec,
            cooldown_until=cooldown_until,
            halted_reason=halted_reason,
        )

        # Save automatic trade lesson for Chief Trader's memory
        margin_ref = max(float(pos["margin_usdt"]), 1.0)
        pnl_pct = round(net_after_all / float(acc["initial_balance"]) * 100.0, 2)
        outcome = "WIN" if net_after_all > 0.5 else ("BREAKEVEN" if net_after_all >= -0.5 else "LOSS")
        lesson = (
            f"{pos['symbol']} {side} 使用 {pos['strategy']}（{pos['regime']}行情），"
            f"入场 {entry:g} -> 出场 {exit_price:g}，结果 {outcome} ({net_after_all:+.2f} USDT)，原因：{reason}。"
        )
        lesson_id = await self.db.save_lesson(
            {
                "mode": "paper",
                "position_id": position_id,
                "symbol": pos["symbol"],
                "side": side,
                "strategy": pos["strategy"],
                "regime": pos["regime"],
                "pnl_usdt": round(net_after_all, 2),
                "pnl_pct": pnl_pct,
                "outcome": outcome,
                "close_reason": reason,
                "lesson_summary": lesson,
            }
        )

        return {
            "status": "closed",
            "position_id": position_id,
            "lesson_id": lesson_id,
            "symbol": pos["symbol"],
            "realized_pnl": round(net_after_all, 2),
            "halted_reason": halted_reason,
            "summary": f"模拟平仓: {pos['symbol']} {side} @ {exit_price:g} | 净盈亏 {net_after_all:+.2f} USDT | {reason}",
        }

    async def cancel_pending_order(self, order_id: int) -> dict[str, Any]:
        await self.db.update_pending_order(order_id, status="CANCELLED")
        return {"status": "cancelled", "order_id": order_id}

    async def emergency_close_all(self, settings: AppSettings, prices: dict[str, float]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for o in await self.db.get_pending_orders("paper"):
            await self.db.update_pending_order(o["id"], status="CANCELLED")
            results.append({"type": "cancelled_order", "symbol": o["symbol"]})
        for p in await self.db.get_open_positions("paper"):
            px = prices.get(p["symbol"]) or float(p["mark_price"])
            res = await self.close_position(settings, p["id"], px, reason="用户触发一键紧急全平")
            results.append(res)
        return results
