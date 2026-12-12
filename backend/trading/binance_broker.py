"""Authenticated CCXT Binance USD-M Futures broker for Binance Demo Trading & Live modes.

Features:
- Uses CCXT `enable_demo_trading(True)` (Binance's 2025/2026 unified Futures Demo Trading `demo-fapi.binance.com`).
- Enforces isolated margin, leverage cap, and exchange-side `STOP_MARKET` (`closePosition=True`) + `TAKE_PROFIT_MARKET`.
- Safely handles LIMIT orders by attaching SL/TP immediately once filled on exchange, and cancels expired unfilled limits.
- Reconciles live positions, unrealized PnL, TP1 partial fills (auto breakeven SL replacement), and closed positions.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import ccxt.async_support as ccxt

from backend.config import AppSettings
from backend.database import Database, utc_now_iso
from backend.trading.risk_engine import BREAKEVEN_FEE_BUFFER, compute_chandelier_sl, compute_peak_price

logger = logging.getLogger(__name__)


class BinanceFuturesBroker:
    """Executes and reconciles USD-M Perpetual orders on Binance Demo Trading (`testnet`) or Live (`live`)."""

    def __init__(self, database: Database) -> None:
        self.db = database
        self._last_orphan_sweep_ts: float = 0.0

    def _create_exchange(self, settings: AppSettings, mode: str) -> ccxt.binanceusdm:
        if mode == "testnet":
            api_key = settings.trading.binance_testnet_key.strip()
            secret = settings.trading.binance_testnet_secret.strip()
        elif mode == "live":
            if not settings.trading.live_confirmed:
                raise RuntimeError("实盘模式尚未勾选「二次安全确认」，禁止访问实盘下单接口。")
            api_key = settings.trading.binance_api_key.strip()
            secret = settings.trading.binance_api_secret.strip()
        else:
            raise RuntimeError(f"Unsupported exchange broker mode: {mode}")

        if not api_key or not secret:
            label = "币安官方模拟盘 (Demo Trading)" if mode == "testnet" else "币安实盘 (Live)"
            raise RuntimeError(f"未配置 {label} API Key / Secret。")

        exchange = ccxt.binanceusdm(
            {
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": True,
                "aiohttp_trust_env": True,
                "options": {"defaultType": "future", "adjustForTimeDifference": True},
            }
        )
        if mode == "testnet":
            if hasattr(exchange, "enable_demo_trading"):
                exchange.enable_demo_trading(True)
            else:
                exchange.set_sandbox_mode(True)
        return exchange

    def _to_ccxt_symbol(self, binance_sym: str) -> str:
        base = binance_sym.replace("USDT", "")
        return f"{base}/USDT:USDT"

    async def test_connection(self, settings: AppSettings, mode: str) -> dict[str, Any]:
        """Verify API key, IP whitelist, futures permission, position mode, and USDT balance."""
        exchange = self._create_exchange(settings, mode)
        try:
            bal = await exchange.fetch_balance()
            usdt = bal.get("USDT", {})
            wallet = float(usdt.get("total", 0.0) or 0.0)
            free = float(usdt.get("free", 0.0) or 0.0)
            info = bal.get("info", {})
            unreal = float(info.get("totalUnrealizedProfit", 0.0) or 0.0)

            position_mode = "单向持仓 (One-Way)"
            hedge_warning = ""
            try:
                pm = await exchange.fapiPrivateGetPositionSideDual()
                if pm.get("dualSidePosition") in (True, "true", "True"):
                    position_mode = "双向持仓 (Hedge Mode)"
                    hedge_warning = "检测到你的币安合约处于「双向持仓模式」，请在币安合约设置中切换为「单向持仓模式」后再开启自动下单！"
            except Exception:
                pass

            return {
                "ok": True,
                "mode": mode,
                "wallet_balance_usdt": round(wallet, 2),
                "available_usdt": round(free, 2),
                "unrealized_pnl": round(unreal, 2),
                "position_mode": position_mode,
                "warning": hedge_warning,
                "message": f"币安 {mode.upper()} 接口连通成功！合约账户余额 ${wallet:,.2f} USDT（可用 ${free:,.2f}），持仓模式：{position_mode}。",
            }
        finally:
            await exchange.close()

    async def get_account_summary(self, settings: AppSettings, mode: str) -> dict[str, Any]:
        exchange = self._create_exchange(settings, mode)
        try:
            bal = await exchange.fetch_balance()
            usdt = bal.get("USDT", {})
            wallet = float(usdt.get("total", 0.0) or 0.0)
            free = float(usdt.get("free", 0.0) or 0.0)
            used = float(usdt.get("used", 0.0) or 0.0)
            info = bal.get("info", {})
            unreal = float(info.get("totalUnrealizedProfit", 0.0) or 0.0)
            equity = wallet + unreal
            acc = await self.db.ensure_account(mode, equity or 100.0)
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            updates: dict[str, Any] = {"wallet_balance": round(wallet, 2)}

            # Auto-heal poisoned baseline (e.g. $10,000 paper default recorded before live API key was configured)
            closed_any = await self.db.get_closed_positions(mode, limit=1)
            if (
                equity > 0
                and not closed_any
                and abs(float(acc.get("initial_balance") or 0.0) - settings.trading.initial_paper_balance) < 1.0
                and abs(equity - float(acc.get("initial_balance") or 0.0)) > max(equity * 0.5, 50.0)
            ):
                logger.info("Auto-healing %s account baseline from %.2f to real equity %.2f", mode, acc["initial_balance"], equity)
                updates["initial_balance"] = round(equity, 2)
                updates["daily_start_equity"] = round(equity, 2)
                updates["daily_start_date"] = today
                updates["halted_reason"] = None
            elif acc.get("daily_start_date") != today:
                updates["daily_start_equity"] = round(equity, 2)
                updates["daily_start_date"] = today
                updates["halted_reason"] = None
            daily_start = float(updates.get("daily_start_equity") or acc.get("daily_start_equity") or equity or 1.0)
            daily_dd_pct = max(0.0, (daily_start - equity) / daily_start * 100.0) if (daily_start > 0 and equity > 0) else 0.0
            if (
                daily_dd_pct >= settings.risk.daily_loss_limit_pct
                and not updates.get("halted_reason")
                and not acc.get("halted_reason")
                and updates.get("daily_start_date") != today
            ):
                updates["halted_reason"] = f"实盘触发单日亏损熔断 ({daily_dd_pct:.2f}% >= {settings.risk.daily_loss_limit_pct:.1f}%)"
            acc = await self.db.update_account(mode, **updates)

            daily_start = float(acc.get("daily_start_equity") or equity or 1.0)
            daily_pnl = equity - daily_start
            init_bal = float(acc["initial_balance"] or equity or 1.0)
            return {
                "mode": mode,
                "wallet_balance": round(wallet, 2),
                "initial_balance": round(init_bal, 2),
                "unrealized_pnl": round(unreal, 2),
                "equity": round(equity, 2),
                "used_margin": round(used, 2),
                "available_balance": round(free, 2),
                "daily_pnl": round(daily_pnl, 2),
                "daily_pnl_pct": round(daily_pnl / daily_start * 100.0, 2) if daily_start > 0 else 0.0,
                "total_pnl": round(equity - init_bal, 2),
                "total_pnl_pct": round((equity - init_bal) / max(init_bal, 1.0) * 100.0, 2),
                "consecutive_losses": int(acc.get("consecutive_losses", 0)),
                "cooldown_until": acc.get("cooldown_until"),
                "halted_reason": acc.get("halted_reason"),
                "daily_start_equity": round(daily_start, 2),
            }
        finally:
            await exchange.close()

    async def execute_order(
        self,
        settings: AppSettings,
        mode: str,
        sized_order: dict[str, Any],
        decision_id: int | None = None,
    ) -> dict[str, Any]:
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ccxt_sym = self._to_ccxt_symbol(sized_order["symbol"])

            if sized_order["action"] == "CLOSE_POSITION":
                return await self._close_symbol_on_exchange(
                    exchange, mode, sized_order["symbol"], reason="AI 大总管主动平仓", settings=settings
                )

            side = sized_order["side"]
            ccxt_side = "buy" if side == "LONG" else "sell"
            lev = int(max(1, round(sized_order["leverage"])))

            # Ensure isolated margin (fail-closed: only ignore Binance -4046 already-isolated message)
            try:
                await exchange.set_margin_mode("isolated", ccxt_sym)
            except Exception as margin_exc:
                msg_low = str(margin_exc).lower()
                if "-4046" not in msg_low and "no need to change margin type" not in msg_low:
                    raise RuntimeError(f"{sized_order['symbol']} 切换逐仓模式失败，拒绝在未知保证金模式下开单: {margin_exc}") from margin_exc
            actual_lev = lev
            try:
                await exchange.set_leverage(lev, ccxt_sym)
            except Exception as exc:
                logger.warning("set_leverage(%s) warning for %s: %s", lev, ccxt_sym, exc)
                for fallback_lev in (15, 10, 5):
                    if fallback_lev < lev:
                        try:
                            await exchange.set_leverage(fallback_lev, ccxt_sym)
                            actual_lev = fallback_lev
                            break
                        except Exception:
                            continue

            raw_qty = sized_order["quantity"]
            if actual_lev < lev and sized_order.get("sizing_mode") == "fixed_margin":
                raw_qty = raw_qty * (actual_lev / lev)
            lev = actual_lev
            qty = float(exchange.amount_to_precision(ccxt_sym, raw_qty))
            if qty <= 0:
                raise RuntimeError(f"计算后的下单数量 {qty} 小于币安最小下单精度（请检查账户余额是否过小）")

            # Pre-check exchange minimum notional cost (e.g. BTCUSDT >= $100) before sending order
            try:
                mkt = exchange.market(ccxt_sym) if hasattr(exchange, "market") else {}
                min_cost = float((mkt.get("limits") or {}).get("cost", {}).get("min") or 0.0)
                est_cost = qty * float(sized_order["entry_price"])
                if min_cost > 0 and est_cost < min_cost:
                    raise RuntimeError(
                        f"{sized_order['symbol']} 币安最小名义下单额要求 >= ${min_cost:g}，当前下单额仅 ${est_cost:.1f}，已跳过避免交易所拒单"
                    )
            except RuntimeError:
                raise
            except Exception:
                pass

            sl_px = float(exchange.price_to_precision(ccxt_sym, sized_order["stop_loss"]))
            tp1_px = float(exchange.price_to_precision(ccxt_sym, sized_order["tp1_price"]))
            tp2_px = float(exchange.price_to_precision(ccxt_sym, sized_order["tp2_price"]))

            # Deterministic Binance-compliant clientOrderId (<= 36 chars) + pre-submit WAL intent
            dec_tag = str(decision_id) if decision_id is not None else str(int(time.time() // 60))
            sym_clean = "".join(ch for ch in sized_order["symbol"] if ch.isalnum())[:12]
            client_order_id = f"baq_{mode[0]}_{sym_clean}_{side[0]}_{dec_tag}"[:36]
            await self.db.create_order_intent(
                client_order_id=client_order_id,
                mode=mode,
                symbol=sized_order["symbol"],
                side=side,
                payload={
                    "order_type": sized_order["order_type"],
                    "quantity": qty,
                    "entry_price": sized_order["entry_price"],
                    "stop_loss": sl_px,
                    "tp1_price": tp1_px,
                    "tp2_price": tp2_px,
                    "leverage": lev,
                },
            )

            # Check whether to execute immediately (MARKET) or rest a LIMIT entry
            try:
                if sized_order["order_type"] == "LIMIT":
                    limit_px = float(exchange.price_to_precision(ccxt_sym, sized_order["entry_price"]))
                    main_order = await exchange.create_order(
                        ccxt_sym,
                        "limit",
                        ccxt_side,
                        qty,
                        limit_px,
                        params={"newClientOrderId": client_order_id},
                    )
                    order_status = str(main_order.get("status", "")).lower()
                    if order_status != "closed":
                        now = datetime.now(timezone.utc)
                        expires = now + timedelta(hours=settings.trading.limit_order_expiry_hours)
                        ex_oid = str(main_order.get("id", ""))
                        await self.db.update_order_intent(client_order_id, "PENDING_LIMIT", exchange_order_id=ex_oid)
                        oid = await self.db.create_pending_order(
                            {
                                "mode": mode,
                                "symbol": sized_order["symbol"],
                                "side": side,
                                "strategy": sized_order["strategy"],
                                "regime": sized_order["regime"],
                                "order_type": "LIMIT",
                                "status": "PENDING",
                                "limit_price": limit_px,
                                "quantity": qty,
                                "notional_usdt": sized_order["notional_usdt"],
                                "margin_usdt": sized_order["margin_usdt"],
                                "leverage": lev,
                                "stop_loss": sl_px,
                                "tp1_price": tp1_px,
                                "tp2_price": tp2_px,
                                "risk_usdt": sized_order["risk_usdt"],
                                "rr_ratio": sized_order["rr_ratio"],
                                "decision_id": decision_id,
                                "exchange_order_id": ex_oid,
                                "created_at": now.isoformat(),
                                "expires_at": expires.isoformat(),
                                "updated_at": now.isoformat(),
                            }
                        )
                        return {
                            "status": "pending_limit",
                            "order_id": oid,
                            "exchange_order_id": ex_oid,
                            "client_order_id": client_order_id,
                            "summary": f"[{mode.upper()}] 已在币安挂 {sized_order['symbol']} {side} 限价单 @ {limit_px:g}（成交后自动补挂硬止损 SL={sl_px:g}）",
                        }
                    fill_px = float(main_order.get("average") or main_order.get("price") or limit_px)
                    filled_qty = float(main_order.get("filled") or 0.0) or qty
                else:
                    main_order = await exchange.create_order(
                        ccxt_sym,
                        "market",
                        ccxt_side,
                        qty,
                        params={"newClientOrderId": client_order_id},
                    )
                    fill_px = float(main_order.get("average") or main_order.get("price") or sized_order["entry_price"])
                    filled_qty = float(main_order.get("filled") or 0.0) or qty
                qty = filled_qty
                await self.db.update_order_intent(
                    client_order_id, "FILLED_ATTACHING_SL", exchange_order_id=str(main_order.get("id", ""))
                )
            except Exception as ord_exc:
                await self.db.update_order_intent(client_order_id, "FAILED", error_msg=str(ord_exc)[:300])
                raise

            # Immediately place exchange-side hard SL + TP1/TP2 conditional orders;
            # ZERO-TOLERANCE NAKED GUARD: if hard SL cannot be attached after retries, immediately close position!
            try:
                sl_id, tp_id, sl_px = await self._attach_sl_tp_orders(
                    exchange, settings, ccxt_sym, side, qty, sl_px, tp1_px, tp2_px, ref_price=fill_px
                )
            except Exception as sl_exc:
                logger.error("CRITICAL: Hard SL attach failed on %s (%s); closing naked position immediately!", ccxt_sym, sl_exc)
                try:
                    close_side = "sell" if side == "LONG" else "buy"
                    await self._cancel_all_symbol_orders(exchange, ccxt_sym)
                    await exchange.create_order(ccxt_sym, "market", close_side, qty, params={"reduceOnly": True})
                    await self._cancel_all_symbol_orders(exchange, ccxt_sym)
                except Exception as close_exc:
                    logger.error("Emergency close after SL attach failure also errored: %s", close_exc)
                await self.db.update_order_intent(client_order_id, "SL_FAILED_EMERGENCY_CLOSED", error_msg=str(sl_exc)[:300])
                raise RuntimeError(f"币安端硬止损挂单失败，为防 20x 裸奔已自动紧急市价平仓撤离: {sl_exc}") from sl_exc

            await self.db.update_order_intent(client_order_id, "FILLED_PROTECTED")
            pos_id = await self.db.create_position(
                {
                    "mode": mode,
                    "symbol": sized_order["symbol"],
                    "side": side,
                    "strategy": sized_order["strategy"],
                    "regime": sized_order["regime"],
                    "status": "OPEN",
                    "entry_price": fill_px,
                    "mark_price": fill_px,
                    "peak_price": fill_px,
                    "quantity": qty,
                    "remaining_qty": qty,
                    "notional_usdt": round(qty * fill_px, 2),
                    "margin_usdt": round(qty * fill_px / lev, 2),
                    "leverage": lev,
                    "stop_loss": sl_px,
                    "initial_stop_loss": sl_px,
                    "tp1_price": tp1_px,
                    "tp2_price": tp2_px,
                    "risk_usdt": sized_order["risk_usdt"],
                    "rr_ratio": sized_order["rr_ratio"],
                    "decision_id": decision_id,
                    "exchange_order_id": str(main_order.get("id", "")),
                    "exchange_sl_id": sl_id,
                    "exchange_tp_id": tp_id,
                    "opened_at": utc_now_iso(),
                }
            )
            return {
                "status": "submitted",
                "position_id": pos_id,
                "exchange_order_id": str(main_order.get("id", "")),
                "summary": f"[{mode.upper()}] 币安成交 {sized_order['symbol']} {side} {lev}x qty={qty} @ {fill_px:g}，交易所端硬止损 SL={sl_px:g} / TP1={tp1_px:g} 已挂好",
            }
        finally:
            await exchange.close()

    async def _cancel_all_symbol_orders(self, exchange: ccxt.binanceusdm, ccxt_sym: str) -> None:
        """Cancel BOTH regular open orders AND Binance Algo conditional (STOP_MARKET / TAKE_PROFIT_MARKET) orders."""
        try:
            await exchange.cancel_all_orders(ccxt_sym)
        except Exception as exc:
            logger.debug("cancel_all_orders(regular) note for %s: %s", ccxt_sym, exc)
        try:
            await exchange.cancel_all_orders(ccxt_sym, params={"trigger": True})
        except Exception as exc:
            logger.debug("cancel_all_orders(trigger/algo) note for %s: %s", ccxt_sym, exc)

    async def _cancel_conditional_order(self, exchange: ccxt.binanceusdm, order_id: str, ccxt_sym: str) -> bool:
        """Cancel a conditional STOP_MARKET / TAKE_PROFIT_MARKET order (Binance Algo API first, legacy fallback)."""
        if not order_id:
            return False
        try:
            await exchange.cancel_order(order_id, ccxt_sym, params={"trigger": True})
            return True
        except Exception as algo_exc:
            logger.debug("cancel_order(trigger=True) fallback for %s #%s: %s", ccxt_sym, order_id, algo_exc)
            try:
                await exchange.cancel_order(order_id, ccxt_sym)
                return True
            except Exception as reg_exc:
                logger.warning("Cancel conditional order failed for %s #%s: %s", ccxt_sym, order_id, reg_exc)
                return False

    async def _fetch_all_open_orders(self, exchange: ccxt.binanceusdm, ccxt_sym: str) -> list[dict[str, Any]]:
        """Fetch BOTH regular open orders AND Binance Algo conditional orders for a symbol."""
        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for params in ({}, {"trigger": True}):
            try:
                rows = await exchange.fetch_open_orders(ccxt_sym, params=params) if params else await exchange.fetch_open_orders(ccxt_sym)
                for o in rows or []:
                    oid = str(o.get("id") or o.get("info", {}).get("algoId") or o.get("info", {}).get("orderId") or "")
                    if oid and oid in seen_ids:
                        continue
                    if oid:
                        seen_ids.add(oid)
                    merged.append(o)
            except Exception as exc:
                logger.debug("fetch_open_orders(%s, %s) note: %s", ccxt_sym, params, exc)
        return merged

    @staticmethod
    def _is_sl_order(order: dict[str, Any], close_side: str) -> bool:
        side_str = str(order.get("side") or order.get("info", {}).get("side") or "").lower()
        otype = str(
            order.get("type")
            or order.get("info", {}).get("orderType")
            or order.get("info", {}).get("type")
            or ""
        ).lower()
        return side_str == close_side and "stop" in otype and "profit" not in otype

    async def _sweep_orphan_orders_on_exchange(
        self,
        exchange: ccxt.binanceusdm,
        mode: str,
        live_map: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Find and cancel all hanging conditional/reduceOnly orders on symbols that currently have ZERO open position."""
        if live_map is None:
            ex_positions = await exchange.fetch_positions()
            live_map = {}
            for ep in ex_positions:
                if abs(float(ep.get("contracts") or 0.0)) > 0:
                    raw_sym = str(ep.get("info", {}).get("symbol") or "").upper()
                    if raw_sym:
                        live_map[raw_sym] = ep

        active_syms = set(live_map.keys())
        cleaned_syms: dict[str, int] = {}

        # 1. Sweep ALL Binance Algo conditional open orders (STOP_MARKET / TAKE_PROFIT_MARKET) on closed symbols
        try:
            raw_algo = await exchange.fapiPrivateGetOpenAlgoOrders({})
            algo_list = raw_algo if isinstance(raw_algo, list) else (raw_algo.get("orders") or raw_algo.get("rows") or [] if isinstance(raw_algo, dict) else [])
            orphan_algo_syms: dict[str, int] = {}
            for ao in algo_list:
                sym = str(ao.get("symbol") or "").upper()
                if sym and sym not in active_syms:
                    orphan_algo_syms[sym] = orphan_algo_syms.get(sym, 0) + 1
            for sym, cnt in orphan_algo_syms.items():
                try:
                    await exchange.fapiPrivateDeleteAlgoOpenOrders({"symbol": sym})
                    cleaned_syms[sym] = cleaned_syms.get(sym, 0) + cnt
                except Exception as exc:
                    logger.warning("Failed to delete orphan Algo orders for %s: %s", sym, exc)
        except Exception as exc:
            logger.debug("Account-wide fapiPrivateGetOpenAlgoOrders sweep skipped: %s", exc)

        # 2. Sweep regular reduceOnly / closePosition / conditional exit orders on closed symbols
        # (never cancels non-reduceOnly manual entry LIMIT orders placed by user)
        try:
            raw_open = await exchange.fapiPrivateGetOpenOrders({})
            open_list = raw_open if isinstance(raw_open, list) else []
            for ro in open_list:
                sym = str(ro.get("symbol") or "").upper()
                if not sym or sym in active_syms:
                    continue
                is_reduce = str(ro.get("reduceOnly", "")).lower() == "true" or ro.get("reduceOnly") is True
                is_close_pos = str(ro.get("closePosition", "")).lower() == "true" or ro.get("closePosition") is True
                otype = str(ro.get("type") or "").upper()
                is_cond_exit = "STOP" in otype or "TAKE_PROFIT" in otype
                if is_reduce or is_close_pos or is_cond_exit:
                    oid = ro.get("orderId")
                    if oid is not None:
                        try:
                            await exchange.fapiPrivateDeleteOrder({"symbol": sym, "orderId": oid})
                            cleaned_syms[sym] = cleaned_syms.get(sym, 0) + 1
                        except Exception as exc:
                            logger.warning("Failed to delete orphan regular exit order %s on %s: %s", oid, sym, exc)
        except Exception as exc:
            logger.debug("Account-wide fapiPrivateGetOpenOrders sweep skipped: %s", exc)

        events: list[dict[str, Any]] = []
        for sym, cnt in cleaned_syms.items():
            events.append(
                {
                    "type": "orphan_orders_cleaned",
                    "symbol": sym,
                    "count": cnt,
                    "message": f"[{mode.upper()}] 残留挂单守护：检测到 {sym} 已无持仓但币安仍有 {cnt} 笔残留止盈/止损单，已自动彻底撤销",
                }
            )
        return events

    @staticmethod
    def _is_tp_order(order: dict[str, Any], close_side: str) -> bool:
        side_str = str(order.get("side") or order.get("info", {}).get("side") or "").lower()
        otype = str(
            order.get("type")
            or order.get("info", {}).get("orderType")
            or order.get("info", {}).get("type")
            or ""
        ).lower()
        return side_str == close_side and "profit" in otype

    def _safe_sl_price(
        self,
        exchange: ccxt.binanceusdm,
        ccxt_sym: str,
        side: str,
        desired_sl: float,
        ref_price: float,
        allow_emergency_widen: bool = False,
    ) -> float:
        """Guarantee SL sits strictly on the safe side of ref_price; refuse silent >0.5% widening unless emergency."""
        px = desired_sl
        if ref_price > 0:
            if side == "LONG" and px >= ref_price * 0.996:
                if not allow_emergency_widen and (px - ref_price * 0.995) / max(ref_price, 1e-9) > 0.005:
                    raise RuntimeError(f"止损价 {px:g} 已贴近/高于现价 {ref_price:g}，拒绝静默放宽止损")
                px = ref_price * (0.985 if allow_emergency_widen else 0.995)
            elif side == "SHORT" and px <= ref_price * 1.004:
                if not allow_emergency_widen and (ref_price * 1.005 - px) / max(ref_price, 1e-9) > 0.005:
                    raise RuntimeError(f"止损价 {px:g} 已贴近/低于现价 {ref_price:g}，拒绝静默放宽止损")
                px = ref_price * (1.015 if allow_emergency_widen else 1.005)
        return float(exchange.price_to_precision(ccxt_sym, px))

    async def _attach_sl_tp_orders(
        self,
        exchange: ccxt.binanceusdm,
        settings: AppSettings,
        ccxt_sym: str,
        side: str,
        qty: float,
        sl_px: float,
        tp1_px: float,
        tp2_px: float,
        ref_price: float = 0.0,
    ) -> tuple[str, str, float]:
        close_side = "sell" if side == "LONG" else "buy"
        actual_sl = self._safe_sl_price(exchange, ccxt_sym, side, sl_px, ref_price)

        # Hard Stop-Loss (closePosition=True) with 2-attempt safe retry
        sl_order = None
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                sl_order = await exchange.create_order(
                    ccxt_sym,
                    "STOP_MARKET",
                    close_side,
                    qty,
                    None,
                    params={"stopPrice": actual_sl, "closePosition": True, "workingType": "MARK_PRICE"},
                )
                break
            except Exception as exc:
                last_err = exc
                logger.warning("STOP_MARKET attempt %d failed for %s @ %s: %s", attempt + 1, ccxt_sym, actual_sl, exc)
                try:
                    tk = await exchange.fetch_ticker(ccxt_sym)
                    live_ref = float(tk.get("last") or tk.get("mark") or ref_price or 0.0)
                except Exception:
                    live_ref = ref_price
                if live_ref > 0:
                    fallback_raw = live_ref * (0.982 if side == "LONG" else 1.018)
                    actual_sl = float(exchange.price_to_precision(ccxt_sym, fallback_raw))
        if sl_order is None:
            raise last_err or RuntimeError("无法在币安挂上硬止损单")

        tp1_id = ""
        tp1_qty = float(exchange.amount_to_precision(ccxt_sym, qty * settings.risk.tp1_close_ratio))
        if tp1_qty > 0 and tp1_qty < qty:
            try:
                tp1_order = await exchange.create_order(
                    ccxt_sym,
                    "TAKE_PROFIT_MARKET",
                    close_side,
                    tp1_qty,
                    None,
                    params={"stopPrice": tp1_px, "reduceOnly": True, "workingType": "MARK_PRICE"},
                )
                tp1_id = str(tp1_order.get("id", ""))
            except Exception as exc:
                logger.warning("TP1 conditional order warning for %s: %s", ccxt_sym, exc)
        # Final TP2 closes remaining position cleanly on exchange
        try:
            await exchange.create_order(
                ccxt_sym,
                "TAKE_PROFIT_MARKET",
                close_side,
                qty,
                None,
                params={"stopPrice": tp2_px, "closePosition": True, "workingType": "MARK_PRICE"},
            )
        except Exception as exc:
            logger.warning("TP2 conditional order warning for %s: %s", ccxt_sym, exc)
        return str(sl_order.get("id", "")), tp1_id, actual_sl

    async def _fetch_exact_close_pnl(
        self,
        exchange: ccxt.binanceusdm,
        binance_sym: str,
        opened_at: str | None,
    ) -> dict[str, float] | None:
        """Query Binance USD-M Income History for exact realized PnL, commissions, and funding fees."""
        try:
            start_ms = None
            if opened_at:
                dt = datetime.fromisoformat(opened_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                start_ms = max(0, int(dt.timestamp() * 1000) - 60_000)
            params: dict[str, Any] = {"symbol": binance_sym, "limit": 100}
            if start_ms:
                params["startTime"] = start_ms
            rows = await exchange.fapiPrivateGetIncome(params)
            if not isinstance(rows, list) or not rows:
                return None
            raw_pnl = 0.0
            fees = 0.0
            funding_paid = 0.0
            saw_pnl = False
            for r in rows:
                itype = str(r.get("incomeType") or "").upper()
                amt = float(r.get("income") or 0.0)
                if itype == "REALIZED_PNL":
                    raw_pnl += amt
                    saw_pnl = True
                elif itype == "COMMISSION":
                    fees += -amt  # Binance reports commission as negative
                elif itype == "FUNDING_FEE":
                    funding_paid += -amt  # Negative income = funding paid
            if not saw_pnl:
                return None
            return {
                "realized_pnl": round(raw_pnl - fees, 4),
                "fees_paid": round(max(0.0, fees), 4),
                "funding_paid": round(funding_paid, 4),
            }
        except Exception as exc:
            logger.debug("Exact Binance income reconciliation fallback for %s: %s", binance_sym, exc)
            return None

    async def sync_exchange_state(
        self,
        settings: AppSettings,
        mode: str,
        atr_15m_map: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Reconcile pending limits, live mark prices, TP1 partial fills, post-TP1 trailing stops, exact exits, and orphan orders."""
        open_pos = await self.db.get_open_positions(mode)
        pending = await self.db.get_pending_orders(mode)
        need_orphan_sweep = (time.time() - self._last_orphan_sweep_ts) >= 120.0
        if not open_pos and not pending and not need_orphan_sweep:
            return []

        exchange = self._create_exchange(settings, mode)
        events: list[dict[str, Any]] = []
        now = datetime.now(timezone.utc)
        try:
            await exchange.load_markets()

            # 1. Check resting pending limit orders on Binance
            for order in pending:
                ccxt_sym = self._to_ccxt_symbol(order["symbol"])
                ex_id = order.get("exchange_order_id")
                try:
                    exp_dt = datetime.fromisoformat(order["expires_at"])
                except Exception:
                    exp_dt = now + timedelta(hours=1)

                if not ex_id:
                    continue
                try:
                    ex_order = await exchange.fetch_order(ex_id, ccxt_sym)
                except Exception:
                    continue

                status = str(ex_order.get("status", "")).lower()
                filled_now = float(ex_order.get("filled") or 0.0)
                if status == "closed" or filled_now > 0:
                    fill_px = float(ex_order.get("average") or order["limit_price"])
                    filled_qty = filled_now if filled_now > 0 else float(order["quantity"])
                    if status != "closed":
                        # Partially filled limit order: cancel remaining unfilled slice and immediately protect filled_qty!
                        try:
                            await exchange.cancel_order(ex_id, ccxt_sym)
                        except Exception:
                            pass
                    try:
                        sl_id, tp_id, actual_sl = await self._attach_sl_tp_orders(
                            exchange,
                            settings,
                            ccxt_sym,
                            order["side"],
                            filled_qty,
                            float(order["stop_loss"]),
                            float(order["tp1_price"]),
                            float(order["tp2_price"]),
                            ref_price=fill_px,
                        )
                    except Exception as sl_exc:
                        logger.error("Limit fill SL attach failed on %s (%s); closing naked position!", ccxt_sym, sl_exc)
                        try:
                            close_side = "sell" if order["side"] == "LONG" else "buy"
                            await self._cancel_all_symbol_orders(exchange, ccxt_sym)
                            await exchange.create_order(ccxt_sym, "market", close_side, filled_qty, params={"reduceOnly": True})
                            await self._cancel_all_symbol_orders(exchange, ccxt_sym)
                        except Exception:
                            pass
                        await self.db.update_pending_order(order["id"], status="CANCELLED")
                        events.append(
                            {
                                "type": "order_sl_emergency_close",
                                "symbol": order["symbol"],
                                "message": f"[{mode.upper()}] {order['symbol']} 限价单成交但硬止损补挂失败，为防裸奔已自动紧急平仓",
                            }
                        )
                        continue
                    await self.db.update_pending_order(order["id"], status="FILLED")
                    await self.db.create_position(
                        {
                            "mode": mode,
                            "symbol": order["symbol"],
                            "side": order["side"],
                            "strategy": order["strategy"],
                            "regime": order["regime"],
                            "status": "OPEN",
                            "entry_price": fill_px,
                            "mark_price": fill_px,
                            "peak_price": fill_px,
                            "quantity": filled_qty,
                            "remaining_qty": filled_qty,
                            "notional_usdt": round(filled_qty * fill_px, 2),
                            "margin_usdt": round(filled_qty * fill_px / max(float(order["leverage"]), 1.0), 2),
                            "leverage": float(order["leverage"]),
                            "stop_loss": actual_sl,
                            "initial_stop_loss": actual_sl,
                            "tp1_price": float(order["tp1_price"]),
                            "tp2_price": float(order["tp2_price"]),
                            "risk_usdt": float(order["risk_usdt"]),
                            "rr_ratio": float(order["rr_ratio"]),
                            "decision_id": order.get("decision_id"),
                            "exchange_order_id": ex_id,
                            "exchange_sl_id": sl_id,
                            "exchange_tp_id": tp_id,
                            "opened_at": utc_now_iso(),
                        }
                    )
                    part_tag = "部分成交(已撤余单并保护已成交仓位)" if status != "closed" else "完全成交"
                    events.append(
                        {
                            "type": "order_filled",
                            "symbol": order["symbol"],
                            "message": f"[{mode.upper()}] 限价单{part_tag} {order['symbol']} qty={filled_qty:g} @ {fill_px:g}，已挂上交易所端硬止损 SL={actual_sl:g}",
                        }
                    )
                elif status in ("canceled", "cancelled", "expired", "rejected"):
                    await self.db.update_pending_order(order["id"], status="CANCELLED")
                elif now >= exp_dt:
                    try:
                        await exchange.cancel_order(ex_id, ccxt_sym)
                    except Exception:
                        pass
                    await self.db.update_pending_order(order["id"], status="EXPIRED")
                    events.append(
                        {"type": "order_expired", "symbol": order["symbol"], "message": f"[{mode.upper()}] {order['symbol']} 限价挂单超时已自动撤销"}
                    )
                else:
                    # Runaway limit protection: if price already surged >=80% toward TP1 without filling, cancel to avoid catching a falling knife later
                    try:
                        ticker = await exchange.fetch_ticker(ccxt_sym)
                        live_px = float(ticker.get("last") or ticker.get("mark") or 0.0)
                    except Exception:
                        live_px = 0.0
                    lim_px = float(order["limit_price"])
                    tp1_px = float(order["tp1_price"])
                    runaway = False
                    if live_px > 0 and lim_px > 0 and tp1_px > 0:
                        if order["side"] == "LONG" and tp1_px > lim_px:
                            runaway = live_px >= lim_px + (tp1_px - lim_px) * 0.80
                        elif order["side"] == "SHORT" and tp1_px < lim_px:
                            runaway = live_px <= lim_px - (lim_px - tp1_px) * 0.80
                    if runaway:
                        try:
                            await exchange.cancel_order(ex_id, ccxt_sym)
                        except Exception:
                            pass
                        await self.db.update_pending_order(order["id"], status="EXPIRED")
                        events.append(
                            {
                                "type": "order_runaway_cancelled",
                                "symbol": order["symbol"],
                                "message": f"[{mode.upper()}] {order['symbol']} 行情已踏空冲至 {live_px:g}（逼近 TP1={tp1_px:g}），自动撤单防止高位回调接飞刀",
                            }
                        )

            # 2. Fetch live Binance positions (used for both open-position reconciliation & orphan order sweep)
            open_pos = await self.db.get_open_positions(mode)
            live_map: dict[str, dict[str, Any]] = {}
            if open_pos or need_orphan_sweep:
                ex_positions = await exchange.fetch_positions()
                for ep in ex_positions:
                    contracts = abs(float(ep.get("contracts") or 0.0))
                    if contracts > 0:
                        raw_sym = str(ep.get("info", {}).get("symbol") or "").upper()
                        if raw_sym:
                            live_map[raw_sym] = ep

            for pos in open_pos:
                sym = pos["symbol"]
                ccxt_sym = self._to_ccxt_symbol(sym)
                live = live_map.get(sym)

                if not live:
                    # Position closed on exchange (SL or TP2 filled, or manual close on Binance App)
                    # Cancel BOTH regular orders AND Binance Algo conditional (TP1/TP2/SL) orders!
                    await self._cancel_all_symbol_orders(exchange, ccxt_sym)
                    ticker = await exchange.fetch_ticker(ccxt_sym)
                    last_px = float(ticker.get("last") or pos["mark_price"])
                    entry = float(pos["entry_price"])
                    rem_qty = float(pos["remaining_qty"])
                    est_pnl = (last_px - entry) * rem_qty if pos["side"] == "LONG" else (entry - last_px) * rem_qty
                    total_pnl = round(float(pos["realized_pnl"]) + est_pnl, 2)
                    fees_paid = float(pos.get("fees_paid") or 0.0)
                    funding_paid = float(pos.get("funding_paid") or 0.0)
                    reconciled_tag = "预估"

                    exact = await self._fetch_exact_close_pnl(exchange, sym, pos.get("opened_at"))
                    if exact is not None:
                        total_pnl = round(exact["realized_pnl"], 2)
                        fees_paid = exact["fees_paid"]
                        funding_paid = exact["funding_paid"]
                        reconciled_tag = "币安真实账单已核对"

                    net_after_funding = round(total_pnl - funding_paid, 2)
                    peak_px = compute_peak_price(pos["side"], entry, pos.get("peak_price"), last_px)
                    await self.db.update_position(
                        pos["id"],
                        status="CLOSED",
                        mark_price=last_px,
                        peak_price=peak_px,
                        remaining_qty=0.0,
                        realized_pnl=total_pnl,
                        fees_paid=fees_paid,
                        funding_paid=funding_paid,
                        unrealized_pnl=0.0,
                        close_reason="交易所端止损/止盈已成交",
                        closed_at=utc_now_iso(),
                    )
                    cd_note = await self._record_live_loss_cooldown(
                        settings, mode, net_after_funding, bool(pos.get("breakeven_moved"))
                    )
                    outcome = "WIN" if net_after_funding > 0.5 else ("BREAKEVEN" if net_after_funding >= -0.5 else "LOSS")
                    lesson_id = await self.db.save_lesson(
                        {
                            "mode": mode,
                            "position_id": pos["id"],
                            "symbol": sym,
                            "side": pos["side"],
                            "strategy": pos["strategy"],
                            "regime": pos["regime"],
                            "pnl_usdt": net_after_funding,
                            "pnl_pct": round(net_after_funding / max(float(pos.get("margin_usdt") or 1.0), 1.0) * 100.0, 2),
                            "outcome": outcome,
                            "close_reason": "交易所端止损/止盈已成交",
                            "lesson_summary": f"[{mode.upper()}] {sym} {pos['side']} ({pos['strategy']}) 交易所端平仓 @ {last_px:g}，净盈亏 {net_after_funding:+.2f} USDT（{reconciled_tag}，手续费 ${fees_paid:.2f}）。",
                        }
                    )
                    events.append(
                        {
                            "type": "position_closed",
                            "symbol": sym,
                            "position_id": pos["id"],
                            "lesson_id": lesson_id,
                            "message": f"[{mode.upper()}] {sym} 已在币安端平仓（净盈亏 {net_after_funding:+.2f} USDT · {reconciled_tag}），残留条件单/挂单已彻底清理{cd_note}",
                        }
                    )
                    continue

                live_qty = abs(float(live.get("contracts") or pos["remaining_qty"]))
                mark_px = float(live.get("markPrice") or pos["mark_price"])
                unreal = float(live.get("unrealizedPnl") or 0.0)
                peak_px = compute_peak_price(pos["side"], float(pos["entry_price"]), pos.get("peak_price"), mark_px)

                # Missing Hard-SL Watchdog (Algo-aware!): verify exactly 1 active STOP_MARKET order protects this live position
                try:
                    open_orders = await self._fetch_all_open_orders(exchange, ccxt_sym)
                    close_side = "sell" if pos["side"] == "LONG" else "buy"
                    sl_orders = [o for o in open_orders if self._is_sl_order(o, close_side)]
                    tp_orders = [o for o in open_orders if self._is_tp_order(o, close_side)]
                    if not tp_orders:
                        events.append(
                            {
                                "type": "missing_tp_warning",
                                "symbol": sym,
                                "message": f"[{mode.upper()}] 止盈守护告警：检测到 {sym} 缺少交易所端 TAKE_PROFIT 条件单，请注意核查",
                            }
                        )
                    if not sl_orders and mark_px > 0:
                        reattach_sl = self._safe_sl_price(
                            exchange, ccxt_sym, pos["side"], float(pos["stop_loss"]), mark_px, allow_emergency_widen=True
                        )
                        new_sl = await exchange.create_order(
                            ccxt_sym,
                            "STOP_MARKET",
                            close_side,
                            live_qty,
                            None,
                            params={"stopPrice": reattach_sl, "closePosition": True, "workingType": "MARK_PRICE"},
                        )
                        await self.db.update_position(
                            pos["id"],
                            stop_loss=reattach_sl,
                            exchange_sl_id=str(new_sl.get("id", "")),
                        )
                        pos["stop_loss"] = reattach_sl
                        pos["exchange_sl_id"] = str(new_sl.get("id", ""))
                        events.append(
                            {
                                "type": "sl_reattached",
                                "symbol": sym,
                                "message": f"[{mode.upper()}] 安全守护：检测到 {sym} 币安硬止损单缺失，已自动补挂 STOP_MARKET @ {reattach_sl:g}",
                            }
                        )
                    elif len(sl_orders) > 1:
                        # Auto-deduplicate any stacked duplicate STOP_MARKET orders, keeping our tracked or newest SL
                        tracked_id = str(pos.get("exchange_sl_id") or "")
                        sl_orders.sort(
                            key=lambda o: (
                                str(o.get("id") or "") == tracked_id,
                                int(o.get("timestamp") or o.get("info", {}).get("updateTime") or 0),
                                str(o.get("id") or ""),
                            ),
                            reverse=True,
                        )
                        keep_id = str(sl_orders[0].get("id") or "")
                        removed = 0
                        for extra in sl_orders[1:]:
                            ex_oid = str(extra.get("id") or extra.get("info", {}).get("algoId") or "")
                            if ex_oid and ex_oid != keep_id:
                                if await self._cancel_conditional_order(exchange, ex_oid, ccxt_sym):
                                    removed += 1
                        if keep_id and keep_id != tracked_id:
                            await self.db.update_position(pos["id"], exchange_sl_id=keep_id)
                        if removed:
                            events.append(
                                {
                                    "type": "duplicate_sl_cleaned",
                                    "symbol": sym,
                                    "message": f"[{mode.upper()}] 已自动清理 {sym} 多余重复的 {removed} 笔硬止损挂单（保留最新有效止损单）",
                                }
                            )
                except Exception as wd_exc:
                    logger.debug("Missing SL watchdog check skipped for %s: %s", sym, wd_exc)

                # Detect TP1 partial fill -> move exchange-side SL to breakeven automatically
                if (
                    not pos["tp1_hit"]
                    and settings.risk.auto_breakeven_after_tp1
                    and live_qty < float(pos["quantity"]) * 0.85
                ):
                    entry = float(pos["entry_price"])
                    cur_sl = float(pos["stop_loss"])
                    be_raw = entry * (1.0 + BREAKEVEN_FEE_BUFFER) if pos["side"] == "LONG" else entry * (1.0 - BREAKEVEN_FEE_BUFFER)
                    be_px = float(exchange.price_to_precision(ccxt_sym, be_raw))
                    if pos["side"] == "LONG":
                        if be_px <= entry:
                            be_px = round(be_raw, 8)
                        be_px = max(cur_sl, be_px)
                    else:
                        if be_px >= entry:
                            be_px = max(1e-8, round(be_raw, 8))
                        be_px = min(cur_sl, be_px)
                    close_side = "sell" if pos["side"] == "LONG" else "buy"
                    try:
                        sl_id_str = str(pos.get("exchange_sl_id") or "")
                        if (pos["side"] == "LONG" and be_px > cur_sl) or (pos["side"] == "SHORT" and be_px < cur_sl):
                            await self._cancel_existing_sl_orders(exchange, ccxt_sym, close_side, pos.get("exchange_sl_id"))
                            new_sl = await exchange.create_order(
                                ccxt_sym,
                                "STOP_MARKET",
                                close_side,
                                live_qty,
                                None,
                                params={"stopPrice": be_px, "closePosition": True, "workingType": "MARK_PRICE"},
                            )
                            sl_id_str = str(new_sl.get("id", ""))
                        await self.db.update_position(
                            pos["id"],
                            tp1_hit=1,
                            breakeven_moved=1,
                            stop_loss=be_px,
                            exchange_sl_id=sl_id_str,
                            remaining_qty=live_qty,
                            mark_price=mark_px,
                            peak_price=peak_px,
                            unrealized_pnl=round(unreal, 4),
                        )
                        events.append(
                            {
                                "type": "tp1_partial",
                                "symbol": sym,
                                "message": f"[{mode.upper()}] {sym} TP1 已部分止盈，交易所端止损已自动上移至保本位 {be_px:g}",
                            }
                        )
                        continue
                    except Exception as exc:
                        logger.warning("Failed to replace SL to breakeven on exchange for %s: %s", sym, exc)
                        await self._reattach_fallback_sl(exchange, ccxt_sym, pos, close_side, live_qty, cur_sl, mark_px)

                # Post-TP1 Chuck LeBeau Chandelier Exit Trailing Stop (anchored on peak_price)
                if pos["tp1_hit"] and settings.risk.trailing_stop_after_tp1 and mark_px > 0:
                    cur_sl = float(pos["stop_loss"])
                    init_sl = float(pos.get("initial_stop_loss") or cur_sl)
                    atr15 = float((atr_15m_map or {}).get(sym) or 0.0)
                    cand_sl = compute_chandelier_sl(
                        pos["side"],
                        float(pos["entry_price"]),
                        init_sl,
                        cur_sl,
                        peak_px,
                        mark_px,
                        atr15,
                    )
                    if cand_sl is not None:
                        trail_px = float(exchange.price_to_precision(ccxt_sym, cand_sl))
                        valid_trail = (
                            (pos["side"] == "LONG" and trail_px > cur_sl and trail_px < mark_px * 0.996)
                            or (pos["side"] == "SHORT" and trail_px < cur_sl and trail_px > mark_px * 1.004)
                        )
                        if valid_trail:
                            close_side = "sell" if pos["side"] == "LONG" else "buy"
                            try:
                                await self._cancel_existing_sl_orders(exchange, ccxt_sym, close_side, pos.get("exchange_sl_id"))
                                tr_sl = await exchange.create_order(
                                    ccxt_sym,
                                    "STOP_MARKET",
                                    close_side,
                                    live_qty,
                                    None,
                                    params={"stopPrice": trail_px, "closePosition": True, "workingType": "MARK_PRICE"},
                                )
                                await self.db.update_position(
                                    pos["id"],
                                    stop_loss=trail_px,
                                    exchange_sl_id=str(tr_sl.get("id", "")),
                                    remaining_qty=live_qty,
                                    mark_price=mark_px,
                                    peak_price=peak_px,
                                    unrealized_pnl=round(unreal, 4),
                                )
                                events.append(
                                    {
                                        "type": "trailing_stop_moved",
                                        "symbol": sym,
                                        "message": f"[{mode.upper()}] {sym} TP1 后 Chandelier 移动追踪止盈推进：币安硬止损已步进至 {trail_px:g}（极值 {peak_px:g}）锁住波段利润",
                                    }
                                )
                                continue
                            except Exception as exc:
                                logger.warning("Trailing stop update warning for %s: %s", sym, exc)
                                await self._reattach_fallback_sl(exchange, ccxt_sym, pos, close_side, live_qty, cur_sl, mark_px)

                await self.db.update_position(
                    pos["id"],
                    remaining_qty=live_qty,
                    mark_price=mark_px,
                    peak_price=peak_px,
                    unrealized_pnl=round(unreal, 4),
                )

            # 2B. Bidirectional reconciliation (Exchange -> DB): adopt any unknown live position & attach emergency SL!
            tracked_syms = {p["symbol"] for p in await self.db.get_open_positions(mode)}
            for raw_sym, live in live_map.items():
                if raw_sym in tracked_syms:
                    continue
                ex_qty = abs(float(live.get("contracts") or 0.0))
                if ex_qty <= 0:
                    continue
                side_raw = str(live.get("side") or "").upper()
                amt_raw = float(live.get("info", {}).get("positionAmt") or 0.0)
                ex_side = "SHORT" if (side_raw == "SHORT" or amt_raw < 0) else "LONG"
                entry_px = float(live.get("entryPrice") or live.get("markPrice") or 0.0)
                mark_px = float(live.get("markPrice") or entry_px)
                ex_lev = max(1.0, float(live.get("leverage") or 1.0))
                ccxt_sym = self._to_ccxt_symbol(raw_sym)
                close_side = "sell" if ex_side == "LONG" else "buy"
                em_sl = entry_px * (0.975 if ex_side == "LONG" else 1.025) if entry_px > 0 else mark_px * (0.975 if ex_side == "LONG" else 1.025)
                sl_id_adopted = ""
                try:
                    existing_orders = await self._fetch_all_open_orders(exchange, ccxt_sym)
                    existing_sls = [o for o in existing_orders if self._is_sl_order(o, close_side)]
                    if existing_sls:
                        sl_id_adopted = str(existing_sls[0].get("id") or "")
                        em_sl = float(existing_sls[0].get("stopPrice") or existing_sls[0].get("info", {}).get("stopPrice") or em_sl)
                    elif mark_px > 0:
                        em_sl = self._safe_sl_price(exchange, ccxt_sym, ex_side, em_sl, mark_px, allow_emergency_widen=True)
                        sl_ord = await exchange.create_order(
                            ccxt_sym,
                            "STOP_MARKET",
                            close_side,
                            ex_qty,
                            None,
                            params={"stopPrice": em_sl, "closePosition": True, "workingType": "MARK_PRICE"},
                        )
                        sl_id_adopted = str(sl_ord.get("id", ""))
                except Exception as adopt_exc:
                    logger.error("Emergency SL attach for adopted position %s failed: %s", raw_sym, adopt_exc)
                tp1_est = entry_px * (1.04 if ex_side == "LONG" else 0.96)
                tp2_est = entry_px * (1.08 if ex_side == "LONG" else 0.92)
                await self.db.create_position(
                    {
                        "mode": mode,
                        "symbol": raw_sym,
                        "side": ex_side,
                        "strategy": "ADOPTED_EXCHANGE_POS",
                        "regime": "UNKNOWN",
                        "status": "OPEN",
                        "entry_price": entry_px,
                        "mark_price": mark_px,
                        "peak_price": mark_px,
                        "quantity": ex_qty,
                        "remaining_qty": ex_qty,
                        "notional_usdt": round(ex_qty * mark_px, 2),
                        "margin_usdt": round(ex_qty * mark_px / ex_lev, 2),
                        "leverage": ex_lev,
                        "stop_loss": em_sl,
                        "initial_stop_loss": em_sl,
                        "tp1_price": tp1_est,
                        "tp2_price": tp2_est,
                        "risk_usdt": round(ex_qty * abs(entry_px - em_sl), 2),
                        "rr_ratio": 1.6,
                        "exchange_sl_id": sl_id_adopted,
                        "opened_at": utc_now_iso(),
                    }
                )
                msg = f"[{mode.upper()}] 双向对账告警：发现交易所未知裸仓 {raw_sym} {ex_side} qty={ex_qty:g} @ {entry_px:g}，已自动收编入库并保护止损 SL={em_sl:g}"
                logger.error(msg)
                events.append({"type": "orphan_position_adopted", "symbol": raw_sym, "message": msg})

            # 3. Account-wide orphan conditional/reduceOnly order sweep (every 2 minutes & immediately after startup)
            if need_orphan_sweep:
                self._last_orphan_sweep_ts = time.time()
                sweep_events = await self._sweep_orphan_orders_on_exchange(exchange, mode, live_map=live_map)
                events.extend(sweep_events)
        finally:
            await exchange.close()
        return events

    async def _reattach_fallback_sl(
        self,
        exchange: ccxt.binanceusdm,
        ccxt_sym: str,
        pos: dict[str, Any],
        close_side: str,
        qty: float,
        desired_sl: float,
        mark_px: float,
    ) -> None:
        """Best-effort guard ensuring a position never stays without an exchange SL after a failed SL replacement."""
        try:
            open_now = await self._fetch_all_open_orders(exchange, ccxt_sym)
            if any(self._is_sl_order(o, close_side) for o in open_now):
                return
            fallback_sl = self._safe_sl_price(exchange, ccxt_sym, pos["side"], desired_sl, mark_px)
            fb_order = await exchange.create_order(
                ccxt_sym,
                "STOP_MARKET",
                close_side,
                qty,
                None,
                params={"stopPrice": fallback_sl, "closePosition": True, "workingType": "MARK_PRICE"},
            )
            await self.db.update_position(pos["id"], exchange_sl_id=str(fb_order.get("id", "")))
        except Exception as exc:
            logger.debug("Fallback SL reattach note for %s: %s", ccxt_sym, exc)

    async def _cancel_existing_sl_orders(
        self, exchange: ccxt.binanceusdm, ccxt_sym: str, close_side: str, tracked_sl_id: str | None = None
    ) -> None:
        """Cancel tracked SL order (and any stray duplicate STOP_MARKET orders) while keeping TP orders untouched."""
        cancelled_any = False
        if tracked_sl_id:
            cancelled_any = await self._cancel_conditional_order(exchange, str(tracked_sl_id), ccxt_sym)
        if not cancelled_any:
            try:
                all_open = await self._fetch_all_open_orders(exchange, ccxt_sym)
                for o in all_open:
                    if self._is_sl_order(o, close_side):
                        oid = str(o.get("id") or o.get("info", {}).get("algoId") or "")
                        if oid:
                            await self._cancel_conditional_order(exchange, oid, ccxt_sym)
            except Exception as exc:
                logger.debug("Fallback SL cleanup note for %s: %s", ccxt_sym, exc)

    async def cleanup_orphan_orders(self, settings: AppSettings, mode: str) -> dict[str, Any]:
        """Manually sweep ALL orphaned conditional/reduceOnly orders on closed symbols & deduplicate SLs on open ones."""
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ex_positions = await exchange.fetch_positions()
            live_map: dict[str, dict[str, Any]] = {}
            for ep in ex_positions:
                if abs(float(ep.get("contracts") or 0.0)) > 0:
                    raw_sym = str(ep.get("info", {}).get("symbol") or "").upper()
                    if raw_sym:
                        live_map[raw_sym] = ep

            sweep_events = await self._sweep_orphan_orders_on_exchange(exchange, mode, live_map=live_map)
            self._last_orphan_sweep_ts = time.time()

            # Also deduplicate any extra STOP_MARKET orders on currently open positions
            dedup_count = 0
            for sym, ep in live_map.items():
                ccxt_sym = self._to_ccxt_symbol(sym)
                close_side = "sell" if ep.get("side") == "long" else "buy"
                all_open = await self._fetch_all_open_orders(exchange, ccxt_sym)
                sl_orders = [o for o in all_open if self._is_sl_order(o, close_side)]
                if len(sl_orders) > 1:
                    sl_orders.sort(
                        key=lambda o: (
                            int(o.get("timestamp") or o.get("info", {}).get("updateTime") or 0),
                            str(o.get("id") or ""),
                        ),
                        reverse=True,
                    )
                    for extra in sl_orders[1:]:
                        oid = str(extra.get("id") or extra.get("info", {}).get("algoId") or "")
                        if oid and await self._cancel_conditional_order(exchange, oid, ccxt_sym):
                            dedup_count += 1

            total_cleaned = sum(int(e.get("count", 0)) for e in sweep_events) + dedup_count
            if total_cleaned > 0:
                syms_str = "、".join(e["symbol"] for e in sweep_events)
                extra_txt = f"，并去重 {dedup_count} 笔重复止损单" if dedup_count else ""
                summary = f"[{mode.upper()}] 已彻底清理币安残留挂单共 {total_cleaned} 笔" + (f"（已平仓币种：{syms_str}）" if syms_str else "") + extra_txt
            else:
                summary = f"[{mode.upper()}] 巡检完成：币安账户当前非常干净，无任何残留止盈/止损挂单"
            return {"cleaned_count": total_cleaned, "events": sweep_events, "dedup_sl_count": dedup_count, "summary": summary}
        finally:
            await exchange.close()

    async def _record_live_loss_cooldown(
        self,
        settings: AppSettings,
        mode: str,
        net_pnl: float,
        breakeven_moved: bool,
    ) -> str:
        """Maintain consecutive loss counter and cooldown_until for live/demo accounts identically to PaperBroker."""
        acc = await self.db.ensure_account(mode, 100.0)
        consec = int(acc.get("consecutive_losses") or 0)
        cooldown_until = acc.get("cooldown_until")
        note = ""
        if net_pnl < -0.2 and not breakeven_moved:
            consec += 1
            if consec >= settings.risk.max_consecutive_losses:
                cooldown_until = (datetime.now(timezone.utc) + timedelta(hours=settings.risk.cooldown_hours)).isoformat()
                note = f"（已连亏 {consec} 笔，自动触发 {settings.risk.cooldown_hours:g}h 冷静期）"
        elif net_pnl > 0.2:
            consec = 0
            cooldown_until = None
        await self.db.update_account(mode, consecutive_losses=consec, cooldown_until=cooldown_until)
        return note

    async def _close_symbol_on_exchange(
        self,
        exchange: ccxt.binanceusdm,
        mode: str,
        binance_sym: str,
        reason: str = "交易所平仓",
        settings: AppSettings | None = None,
    ) -> dict[str, Any]:
        ccxt_sym = self._to_ccxt_symbol(binance_sym)
        await self._cancel_all_symbol_orders(exchange, ccxt_sym)
        positions = await exchange.fetch_positions([ccxt_sym])
        closed_any = False
        fill_px = 0.0
        for p in positions:
            contracts = abs(float(p.get("contracts") or 0.0))
            if contracts > 0:
                close_side = "sell" if p.get("side") == "long" else "buy"
                ord_res = await exchange.create_order(
                    ccxt_sym, "market", close_side, contracts, params={"reduceOnly": True}
                )
                fill_px = float(ord_res.get("average") or ord_res.get("price") or p.get("markPrice") or 0.0)
                closed_any = True
        # Double-sweep BOTH regular & Algo orders after close to guarantee zero leftovers
        await self._cancel_all_symbol_orders(exchange, ccxt_sym)

        if fill_px <= 0:
            try:
                tk = await exchange.fetch_ticker(ccxt_sym)
                fill_px = float(tk.get("last") or 0.0)
            except Exception:
                fill_px = 0.0

        closed_ids: list[int] = []
        lesson_ids: list[int] = []
        for row in await self.db.get_open_positions(mode):
            if row["symbol"] == binance_sym:
                exit_px = fill_px or float(row["mark_price"] or row["entry_price"])
                entry = float(row["entry_price"])
                rem_qty = float(row["remaining_qty"] or row["quantity"])
                est_pnl = (exit_px - entry) * rem_qty if row["side"] == "LONG" else (entry - exit_px) * rem_qty
                total_pnl = round(float(row["realized_pnl"] or 0.0) + est_pnl, 2)
                fees_paid = float(row.get("fees_paid") or 0.0)
                funding_paid = float(row.get("funding_paid") or 0.0)

                exact = await self._fetch_exact_close_pnl(exchange, binance_sym, row.get("opened_at"))
                if exact is not None:
                    total_pnl = round(exact["realized_pnl"], 2)
                    fees_paid = exact["fees_paid"]
                    funding_paid = exact["funding_paid"]
                net_after_funding = round(total_pnl - funding_paid, 2)

                peak_px = compute_peak_price(row["side"], entry, row.get("peak_price"), exit_px)
                await self.db.update_position(
                    row["id"],
                    status="CLOSED",
                    mark_price=exit_px,
                    peak_price=peak_px,
                    remaining_qty=0.0,
                    realized_pnl=total_pnl,
                    fees_paid=fees_paid,
                    funding_paid=funding_paid,
                    unrealized_pnl=0.0,
                    close_reason=reason,
                    closed_at=utc_now_iso(),
                )
                if settings is not None:
                    await self._record_live_loss_cooldown(
                        settings, mode, net_after_funding, bool(row.get("breakeven_moved"))
                    )
                outcome = "WIN" if net_after_funding > 0.5 else ("BREAKEVEN" if net_after_funding >= -0.5 else "LOSS")
                lid = await self.db.save_lesson(
                    {
                        "mode": mode,
                        "position_id": row["id"],
                        "symbol": binance_sym,
                        "side": row["side"],
                        "strategy": row["strategy"],
                        "regime": row["regime"],
                        "pnl_usdt": net_after_funding,
                        "pnl_pct": round(net_after_funding / max(float(row.get("margin_usdt") or 1.0), 1.0) * 100.0, 2),
                        "outcome": outcome,
                        "close_reason": reason,
                        "lesson_summary": f"[{mode.upper()}] {binance_sym} {row['side']} ({row['strategy']}) 平仓 @ {exit_px:g}，净盈亏 {net_after_funding:+.2f} USDT（手续费 ${fees_paid:.2f}），原因：{reason}。",
                    }
                )
                closed_ids.append(int(row["id"]))
                lesson_ids.append(lid)
        return {
            "status": "closed" if closed_any else "ignored",
            "position_ids": closed_ids,
            "lesson_ids": lesson_ids,
            "summary": f"[{mode.upper()}] 已市价平仓并彻底撤销 {binance_sym} 全部普通与条件挂单（{reason}）",
        }

    async def close_symbol_market(
        self, settings: AppSettings, mode: str, binance_sym: str, reason: str = "AI 持仓哨兵平仓"
    ) -> dict[str, Any]:
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            return await self._close_symbol_on_exchange(exchange, mode, binance_sym, reason=reason, settings=settings)
        finally:
            await exchange.close()

    async def update_stop_loss(
        self, settings: AppSettings, mode: str, pos: dict[str, Any], new_sl: float
    ) -> dict[str, Any]:
        """Replace exchange-side STOP_MARKET order with a strictly tighter stop-loss price."""
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ccxt_sym = self._to_ccxt_symbol(pos["symbol"])
            sl_px = float(exchange.price_to_precision(ccxt_sym, new_sl))
            close_side = "sell" if pos["side"] == "LONG" else "buy"
            qty = float(pos.get("remaining_qty") or pos["quantity"])
            await self._cancel_existing_sl_orders(exchange, ccxt_sym, close_side, pos.get("exchange_sl_id"))
            sl_order = await exchange.create_order(
                ccxt_sym,
                "STOP_MARKET",
                close_side,
                qty,
                None,
                params={"stopPrice": sl_px, "closePosition": True, "workingType": "MARK_PRICE"},
            )
            await self.db.update_position(
                pos["id"],
                stop_loss=sl_px,
                exchange_sl_id=str(sl_order.get("id", "")),
            )
            return {
                "status": "updated",
                "stop_loss": sl_px,
                "summary": f"[{mode.upper()}] {pos['symbol']} 币安硬止损已自动收紧至 {sl_px:g}",
            }
        finally:
            await exchange.close()

    async def cancel_pending_order(
        self, settings: AppSettings, mode: str, order: dict[str, Any]
    ) -> dict[str, Any]:
        """Cancel a resting limit order on Binance Futures and mark it CANCELLED locally."""
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ccxt_sym = self._to_ccxt_symbol(order["symbol"])
            ex_id = order.get("exchange_order_id")
            if ex_id:
                try:
                    await exchange.cancel_order(ex_id, ccxt_sym)
                except Exception as exc:
                    logger.warning("Binance cancel_order(%s, %s) warning: %s", ex_id, ccxt_sym, exc)
            await self.db.update_pending_order(order["id"], status="CANCELLED")
            return {
                "status": "cancelled",
                "order_id": order["id"],
                "summary": f"[{mode.upper()}] 已在币安撤销 {order['symbol']} 限价挂单 (#{order['id']})",
            }
        finally:
            await exchange.close()

    async def emergency_close_all(self, settings: AppSettings, mode: str) -> list[dict[str, Any]]:
        exchange = self._create_exchange(settings, mode)
        results: list[dict[str, Any]] = []
        try:
            await exchange.load_markets()
            positions = await exchange.fetch_positions()
            for p in positions:
                contracts = abs(float(p.get("contracts") or 0.0))
                if contracts > 0:
                    sym = p["symbol"]
                    close_side = "sell" if p.get("side") == "long" else "buy"
                    await self._cancel_all_symbol_orders(exchange, sym)
                    await exchange.create_order(sym, "market", close_side, contracts, params={"reduceOnly": True})
                    await self._cancel_all_symbol_orders(exchange, sym)
                    results.append({"symbol": sym, "closed_qty": contracts})
            # Also sweep any leftover conditional/reduceOnly orders across the entire account
            await self._sweep_orphan_orders_on_exchange(exchange, mode, live_map={})
            for o in await self.db.get_pending_orders(mode):
                await self.db.update_pending_order(o["id"], status="CANCELLED")
            for row in await self.db.get_open_positions(mode):
                await self.db.update_position(row["id"], status="CLOSED", close_reason="紧急全平", closed_at=utc_now_iso())
            return results
        finally:
            await exchange.close()
