"""Authenticated CCXT Binance USD-M Futures broker for Binance Demo Trading & Live modes.

Features:
- Uses CCXT `enable_demo_trading(True)` (Binance's 2025/2026 unified Futures Demo Trading `demo-fapi.binance.com`).
- Enforces isolated margin, leverage cap, and exchange-side `STOP_MARKET` (`closePosition=True`) + `TAKE_PROFIT_MARKET`.
- Safely handles LIMIT orders by attaching SL/TP immediately once filled on exchange, and cancels expired unfilled limits.
- Reconciles live positions, unrealized PnL, TP1 partial fills (auto breakeven SL replacement), and closed positions.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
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
        # Symbols with an order intent whose exchange state is unknown; new
        # entries for these symbols are refused until recovery resolves them.
        self._unresolved_symbols: set[str] = set()
        self.entry_allowed = lambda snapshot: not snapshot.trading.paused

    def block_symbols(self, symbols: Any) -> None:
        for sym in symbols or []:
            if sym:
                self._unresolved_symbols.add(str(sym).upper())

    def _create_exchange(self, settings: AppSettings, mode: str, *, streaming: bool = False) -> ccxt.binanceusdm:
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

        factory = ccxt.binanceusdm
        if streaming:
            from ccxt.pro import binanceusdm
            factory = binanceusdm
        exchange = factory(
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

    @staticmethod
    def _derived_client_id(purpose: str, symbol: str, ref: Any) -> str:
        """Deterministic Binance-valid clientOrderId (<=36 chars) for SL/TP/close
        orders, derived from symbol + purpose + entry intent / position ref so a
        retry reuses the exact same id instead of stacking duplicate orders."""
        sym_clean = re.sub(r"[^A-Za-z0-9]", "", str(symbol).upper())[:10]
        digest = hashlib.sha1(f"{purpose}:{symbol}:{ref}".encode()).hexdigest()[:12]
        return f"baq_{purpose}_{sym_clean}_{digest}"[:36]

    @staticmethod
    def _sl_breached(side: str, sl_px: float, ref_price: float) -> bool:
        """True when current price has already crossed the original stop-loss."""
        if ref_price <= 0 or sl_px <= 0:
            return False
        return ref_price <= sl_px if side == "LONG" else ref_price >= sl_px

    async def _alert_critical(self, settings: AppSettings | None, title: str, lines: list[str]) -> None:
        """High-priority alert via the existing notifier + durable DB record.
        Alerting failures are logged, never allowed to mask the real error."""
        message = "；".join(lines)
        logger.error("CRITICAL %s: %s", title, message)
        try:
            await self.db.log_event("CRITICAL", "EXECUTION", f"{title}: {message}")
        except Exception as exc:
            logger.error("Failed to persist critical event %s: %s", title, exc)
        if settings is None:
            return
        try:
            from backend.notify.notifier import notifier

            await notifier.send_alert(settings.notify, title, lines, color="red")
        except Exception as exc:
            logger.error("Critical alert dispatch failed for %s: %s", title, exc)

    async def _fetch_order_by_client_id(
        self,
        exchange: ccxt.binanceusdm,
        ccxt_sym: str,
        client_order_id: str,
        conditional: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Query exchange by clientOrderId after a submit exception/timeout.

        Returns (order, definitive_not_found). (None, False) means the state is
        UNKNOWN (network/API error) and must be treated fail-closed, never as
        'order does not exist'."""
        if not hasattr(exchange, "fetch_order"):
            return None, False
        params: dict[str, Any] = {"origClientOrderId": client_order_id}
        if conditional:
            params["trigger"] = True
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                order = await exchange.fetch_order("", ccxt_sym, params=params)
                if isinstance(order, dict) and (order.get("id") or order.get("status")):
                    return order, False
                return None, False
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "-2013" in msg or "order does not exist" in msg or "unknown order" in msg:
                    return None, True
                if attempt < 2:
                    await asyncio.sleep(0.2 * (attempt + 1))
        logger.warning("fetch_order by clientOrderId %s unknown state: %s", client_order_id, last_exc)
        return None, False

    async def _place_sl_order(
        self,
        exchange: ccxt.binanceusdm,
        ccxt_sym: str,
        side: str,
        qty: float,
        sl_px: float,
        ref: Any,
        attempts: int = 3,
    ) -> dict[str, Any]:
        """Place STOP_MARKET at exactly sl_px (never widened), retrying the SAME
        price with the SAME deterministic clientOrderId. If a retry hits a
        duplicate-id error because the first attempt actually landed, confirm
        via clientOrderId query instead of stacking a second SL."""
        close_side = "sell" if side == "LONG" else "buy"
        binance_sym = ccxt_sym.split("/")[0] + "USDT"
        client_id = self._derived_client_id("sl", binance_sym, ref)
        last_err: Exception | None = None
        for attempt in range(max(1, attempts)):
            try:
                return await exchange.create_order(
                    ccxt_sym,
                    "STOP_MARKET",
                    close_side,
                    qty,
                    None,
                    params={
                        "stopPrice": sl_px,
                        "closePosition": True,
                        "workingType": "MARK_PRICE",
                        "newClientOrderId": client_id,
                    },
                )
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "STOP_MARKET attempt %d failed for %s @ %s (same price retry): %s",
                    attempt + 1,
                    ccxt_sym,
                    sl_px,
                    exc,
                )
                existing, _ = await self._fetch_order_by_client_id(
                    exchange, ccxt_sym, client_id, conditional=True
                )
                if existing is not None and str(existing.get("status", "")).lower() == "open":
                    return existing
        raise last_err or RuntimeError("无法在币安挂上硬止损单")

    async def _emergency_close_position(
        self,
        exchange: ccxt.binanceusdm,
        ccxt_sym: str,
        side: str,
        qty: float,
        ref: Any,
    ) -> bool:
        """Market-close a naked/breached position. Cancels regular (entry) orders
        first but leaves conditional SL/TP in place until the close is confirmed,
        so a failed close never strips the last protection. Returns True only
        when the close is confirmed; False means the position may still be open."""
        close_side = "sell" if side == "LONG" else "buy"
        binance_sym = ccxt_sym.split("/")[0] + "USDT"
        client_id = self._derived_client_id("emc", binance_sym, ref)
        try:
            await exchange.cancel_all_orders(ccxt_sym)
        except Exception as exc:
            logger.debug("cancel_all_orders(regular) before emergency close %s: %s", ccxt_sym, exc)
        closed = False
        try:
            await exchange.create_order(
                ccxt_sym,
                "market",
                close_side,
                qty,
                params={"reduceOnly": True, "newClientOrderId": client_id},
            )
            closed = True
        except Exception as exc:
            logger.error("Emergency close order failed for %s: %s", ccxt_sym, exc)
            existing, _ = await self._fetch_order_by_client_id(exchange, ccxt_sym, client_id)
            if existing is not None and (
                float(existing.get("filled") or 0.0) > 0
                or str(existing.get("status", "")).lower() == "closed"
            ):
                closed = True
        if closed:
            closed = await self._confirmed_flat(exchange, ccxt_sym)
        if closed:
            await self._cancel_all_symbol_orders(exchange, ccxt_sym)
        return closed

    async def _fetch_live_positions(
        self, exchange: ccxt.binanceusdm
    ) -> dict[str, dict[str, Any]] | None:
        """Live position map, or None on fetch failure. Callers MUST skip all
        reconciliation actions on None (an exception is never an empty book)."""
        try:
            ex_positions = await exchange.fetch_positions()
        except Exception as exc:
            logger.error("fetch_positions failed, skipping reconciliation: %s", exc)
            return None
        live_map: dict[str, dict[str, Any]] = {}
        if not isinstance(ex_positions, list):
            return None
        for ep in ex_positions:
            if abs(float(ep.get("contracts") or 0.0)) > 0:
                raw_sym = str(ep.get("info", {}).get("symbol") or "").upper()
                if not raw_sym or raw_sym in live_map or ep.get("info", {}).get("positionSide") in ("LONG", "SHORT"):
                    logger.error("Ambiguous or hedge-mode position snapshot, manual review required")
                    return None
                live_map[raw_sym] = ep
        return live_map

    async def _fetch_live_positions_confirmed(
        self, exchange: ccxt.binanceusdm, db_open_count: int
    ) -> dict[str, dict[str, Any]] | None:
        """_fetch_live_positions plus a sanity confirmation: if DB has open
        positions but the exchange returns empty, fetch a second time before
        anyone cancels orders or marks positions closed."""
        live_map = await self._fetch_live_positions(exchange)
        if live_map is not None and len(live_map) < db_open_count:
            logger.warning("Fewer exchange positions than local records, confirming snapshot")
            live_map = await self._fetch_live_positions(exchange)
        return live_map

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

            if mode != settings.trading.mode or not self.entry_allowed(settings):
                raise RuntimeError("账户、配置或暂停状态发生变化，禁止提交旧开仓指令")
            if hasattr(exchange, "fapiPrivateGetPositionSideDual"):
                position_mode = await exchange.fapiPrivateGetPositionSideDual()
                if str(position_mode.get("dualSidePosition")).lower() != "false":
                    raise RuntimeError("仅支持已确认的单向持仓账户，暂停本次开仓")
            if str(sized_order["symbol"]).upper() in self._unresolved_symbols:
                raise RuntimeError(
                    f"{sized_order['symbol']} 存在状态未决的下单意图（交易所状态未知），"
                    "拒绝新开仓直至启动恢复/对账确认其最终状态"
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
            # Leverage fail-closed: never place an order at an unknown leverage
            # (no silent fallback to a different leverage than risk sizing used).
            try:
                await exchange.set_leverage(lev, ccxt_sym)
            except Exception as lev_exc:
                msg_low = str(lev_exc).lower()
                if "no need" not in msg_low and "not modified" not in msg_low:
                    raise RuntimeError(
                        f"{sized_order['symbol']} 设置杠杆 {lev}x 失败，拒绝在未知杠杆下开单: {lev_exc}"
                    ) from lev_exc

            qty = float(exchange.amount_to_precision(ccxt_sym, sized_order["quantity"]))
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
            inserted = await self.db.create_order_intent(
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
                    "strategy": sized_order.get("strategy"),
                    "regime": sized_order.get("regime"),
                    "notional_usdt": sized_order.get("notional_usdt"),
                    "margin_usdt": sized_order.get("margin_usdt"),
                    "risk_usdt": sized_order.get("risk_usdt"),
                    "rr_ratio": sized_order.get("rr_ratio"),
                    "decision_id": decision_id,
                },
            )
            if not inserted:
                # Same deterministic intent already exists: a previous attempt may
                # have reached the exchange. Never resubmit blindly (duplicate
                # position risk); recovery reconciliation owns its resolution.
                existing = await self.db.get_order_intent(client_order_id)
                status = (existing or {}).get("status", "UNKNOWN")
                if status not in ("FAILED",):
                    self._unresolved_symbols.add(str(sized_order["symbol"]).upper())
                raise RuntimeError(
                    f"下单意图 {client_order_id} 已存在（状态 {status}），拒绝重复提交；"
                    "请等待启动恢复/对账确认交易所最终状态"
                )

            # Submit entry. On ANY exception/timeout the order may still have
            # reached Binance, so reconcile by clientOrderId before deciding:
            # filled -> proceed to SL + DB record; definitively absent -> FAILED;
            # unknown -> UNKNOWN_SUBMIT + block symbol (never mark FAILED blindly).
            limit_px = float(exchange.price_to_precision(ccxt_sym, sized_order["entry_price"]))
            # No await between this last fence and submitting an entry.
            quote_time = sized_order.get("quote_monotonic")
            if not self.entry_allowed(settings) or (quote_time is not None and time.monotonic() - quote_time > 15):
                await self.db.update_order_intent(client_order_id, "FAILED", error_msg="stale settings or quote")
                raise RuntimeError("提交前已暂停、配置更新或报价已过期，未提交开仓指令")
            try:
                if sized_order["order_type"] == "LIMIT":
                    main_order = await exchange.create_order(
                        ccxt_sym,
                        "limit",
                        ccxt_side,
                        qty,
                        limit_px,
                        params={"newClientOrderId": client_order_id},
                    )
                else:
                    main_order = await exchange.create_order(
                        ccxt_sym,
                        "market",
                        ccxt_side,
                        qty,
                        params={"newClientOrderId": client_order_id},
                    )
            except Exception as ord_exc:
                recovered, not_found = await self._fetch_order_by_client_id(
                    exchange, ccxt_sym, client_order_id
                )
                if recovered is None and not_found:
                    await self.db.update_order_intent(client_order_id, "FAILED", error_msg=str(ord_exc)[:300])
                    raise
                if recovered is None:
                    await self.db.update_order_intent(
                        client_order_id, "UNKNOWN_SUBMIT", error_msg=str(ord_exc)[:300]
                    )
                    self._unresolved_symbols.add(str(sized_order["symbol"]).upper())
                    await self._alert_critical(
                        settings,
                        f"下单状态未知 | {sized_order['symbol']}",
                        [
                            f"[{mode.upper()}] {sized_order['symbol']} {side} 下单异常且按 clientOrderId "
                            f"{client_order_id} 查询交易所状态未知，已标记 UNKNOWN_SUBMIT 并禁止该币种新开仓，"
                            f"请立即人工核查币安持仓/挂单。原始错误: {ord_exc}",
                        ],
                    )
                    raise RuntimeError(
                        f"{sized_order['symbol']} 下单异常且交易所状态未知（意图 {client_order_id}），"
                        "已禁止该币种新开仓，请人工核查"
                    ) from ord_exc
                logger.warning(
                    "Entry submit raised (%s) but order %s exists on exchange; reconciling instead of failing",
                    ord_exc,
                    client_order_id,
                )
                main_order = recovered

            order_status = str(main_order.get("status", "")).lower()
            filled_now = float(main_order.get("filled") or 0.0)
            if order_status in ("canceled", "cancelled", "expired", "rejected") and filled_now <= 0:
                await self.db.update_order_intent(
                    client_order_id,
                    "FAILED",
                    exchange_order_id=str(main_order.get("id", "")),
                    error_msg=f"exchange order {order_status}",
                )
                raise RuntimeError(f"{sized_order['symbol']} 交易所订单状态为 {order_status}，未成交")
            if sized_order["order_type"] == "LIMIT" and order_status != "closed" and filled_now <= 0:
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
            if order_status != "closed" and filled_now <= 0:
                # e.g. MARKET order still open with zero fill: state not final.
                await self.db.update_order_intent(
                    client_order_id,
                    "UNKNOWN_SUBMIT",
                    exchange_order_id=str(main_order.get("id", "")),
                    error_msg=f"order status {order_status} with zero fill",
                )
                self._unresolved_symbols.add(str(sized_order["symbol"]).upper())
                raise RuntimeError(
                    f"{sized_order['symbol']} 订单状态 {order_status} 且零成交，状态未决，已禁止该币种新开仓"
                )
            remainder_unknown = False
            if order_status not in ("closed", "canceled", "cancelled", "expired") and filled_now > 0:
                final = await self._cancel_and_query(exchange, ccxt_sym, str(main_order["id"]))
                if final and float(final.get("filled") or 0) >= filled_now:
                    main_order = final
                    filled_now = float(final["filled"])
                else:
                    remainder_unknown = True
                    self.block_symbols([sized_order["symbol"]])
            fill_px = float(
                main_order.get("average")
                or main_order.get("price")
                or (limit_px if sized_order["order_type"] == "LIMIT" else sized_order["entry_price"])
            )
            qty = filled_now if filled_now > 0 else qty
            await self.db.update_order_intent(
                client_order_id, "FILLED_ATTACHING_SL", exchange_order_id=str(main_order.get("id", ""))
            )

            # Immediately place exchange-side hard SL + TP1/TP2 conditional orders;
            # ZERO-TOLERANCE NAKED GUARD: if hard SL cannot be attached after retries, immediately close position!
            try:
                sl_id, tp_id, tp2_id, sl_px = await self._attach_sl_tp_orders(
                    exchange,
                    settings,
                    ccxt_sym,
                    side,
                    qty,
                    sl_px,
                    tp1_px,
                    tp2_px,
                    ref_price=fill_px,
                    ref_id=client_order_id,
                )
            except Exception as sl_exc:
                logger.error("CRITICAL: Hard SL attach failed on %s (%s); closing naked position immediately!", ccxt_sym, sl_exc)
                closed = await self._emergency_close_position(
                    exchange, ccxt_sym, side, qty, ref=client_order_id
                )
                if closed:
                    await self.db.update_order_intent(client_order_id, "SL_FAILED_EMERGENCY_CLOSED", error_msg=str(sl_exc)[:300])
                    raise RuntimeError(f"币安端硬止损挂单失败，为防裸奔已自动紧急市价平仓撤离: {sl_exc}") from sl_exc
                # Emergency close ALSO failed: position is still naked on the
                # exchange. Record it in DB so watchdog keeps tracking it, alert
                # at high priority, and report honestly (no fake success).
                await self.db.update_order_intent(
                    client_order_id, "SL_FAILED_EMERGENCY_CLOSE_FAILED", error_msg=str(sl_exc)[:300]
                )
                try:
                    await self.db.create_position(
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
                            "exchange_sl_id": "",
                            "exchange_tp_id": "",
                            "opened_at": utc_now_iso(),
                        }
                    )
                except Exception as db_exc:
                    logger.error("Failed to record naked position for %s: %s", ccxt_sym, db_exc)
                await self._alert_critical(
                    settings,
                    f"紧急平仓失败·裸仓 | {sized_order['symbol']}",
                    [
                        f"[{mode.upper()}] {sized_order['symbol']} {side} qty={qty:g} @ {fill_px:g} "
                        f"硬止损挂单失败且紧急平仓也失败，仓位仍在币安裸奔（无止损保护），请立即人工平仓/补挂止损！"
                        f"止损错误: {sl_exc}",
                    ],
                )
                raise RuntimeError(
                    f"币安端硬止损挂单失败且紧急平仓也失败，{sized_order['symbol']} 仓位仍在交易所裸奔，"
                    f"已记录入库并告警，请立即人工处理: {sl_exc}"
                ) from sl_exc

            if remainder_unknown:
                await self.db.update_order_intent(client_order_id, "CANCEL_UNKNOWN")
                await self._alert_critical(settings, "部分成交余单未确认", [sized_order["symbol"]])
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
                    "risk_usdt": round(qty * (abs(fill_px - sl_px) + fill_px * (
                        2 * settings.trading.taker_fee_rate + settings.trading.slippage_bps / 10000)), 2),
                    "rr_ratio": sized_order["rr_ratio"],
                    "decision_id": decision_id,
                    "exchange_order_id": str(main_order.get("id", "")),
                    "exchange_sl_id": sl_id,
                    "exchange_tp_id": tp_id,
                    "exchange_tp2_id": tp2_id,
                    "opened_at": self._entry_time(main_order),
                }
            )
            return {
                "status": "submitted",
                "position_id": pos_id,
                "exchange_order_id": str(main_order.get("id", "")),
                "summary": (f"[{mode.upper()}] 币安成交 {sized_order['symbol']} {side} {lev}x qty={qty} @ {fill_px:g}，"
                            f"止损 SL={sl_px:g}，TP1 {'已挂' if tp_id else '未确认'}，TP2 {'已挂' if tp2_id else '未确认'}"
                            + ("，余单撤销待确认" if remainder_unknown else "")),
            }
        finally:
            await exchange.close()

    @staticmethod
    def _entry_time(order: dict[str, Any]) -> str:
        ts = order.get("lastTradeTimestamp") or (order.get("info") or {}).get("updateTime")
        if ts:
            return datetime.fromtimestamp(int(ts) / 1000, timezone.utc).isoformat()
        return utc_now_iso()

    @staticmethod
    async def _cancel_and_query(exchange, symbol: str, oid: str) -> dict[str, Any] | None:
        """Only return a final order with a known cumulative executed quantity."""
        if not oid:
            return None
        for call in (exchange.cancel_order, exchange.fetch_order):
            try:
                result = await call(oid, symbol)
                status = str(result.get("status", "")).lower()
                qty = result.get("filled")
                if qty is None:
                    qty = (result.get("info") or {}).get("executedQty")
                if status in ("canceled", "cancelled", "expired", "rejected", "closed") and qty is not None:
                    return dict(result, filled=float(qty))
            except Exception as exc:
                logger.warning("Entry cancellation pending %s %s (%s)", symbol, oid, type(exc).__name__)
        return None

    async def _retire_unfilled(self, exchange, symbol, order, status="EXPIRED") -> bool:
        result = await self._cancel_and_query(exchange, symbol, str(order.get("exchange_order_id") or ""))
        if result is None or result["filled"] != 0 or str(result["status"]).lower() == "closed":
            return False
        await self.db.update_pending_order(order["id"], status=status)
        return True

    @staticmethod
    def _covers_position(order, side, quantity, stop=None):
        if not BinanceFuturesBroker._is_sl_order(order, side):
            return False
        info = order.get("info") or {}
        def flag(name):
            return str(order.get(name) or info.get(name) or "").lower() == "true"
        if str(info.get("positionSide") or "BOTH") != "BOTH" or str(order.get("status") or "open").lower() != "open":
            return False
        remaining = order.get("remaining")
        if remaining is None:
            remaining = order.get("amount") or 0
        if not flag("closePosition") and not (flag("reduceOnly") and float(remaining) >= quantity):
            return False
        trigger = float(order.get("stopPrice") or order.get("triggerPrice") or info.get("triggerPrice")
                        or info.get("stopPrice") or 0)
        if trigger <= 0 or str(info.get("workingType") or "MARK_PRICE") != "MARK_PRICE":
            return False
        return stop is None or (trigger >= stop if side == "sell" else trigger <= stop)

    @staticmethod
    async def _tp1_filled(exchange, symbol, pos):
        oid = pos.get("exchange_tp_id")
        if not oid:
            return False
        try:
            order = await exchange.fetch_order(str(oid), symbol, params={"trigger": True})
            info = order.get("info") or {}
            child = info.get("actualOrderId")
            if child and str(child) != "0":
                order = await exchange.fetch_order(str(child), symbol)
            return str(order.get("status", "")).lower() == "closed" and float(order.get("filled") or 0) > 0
        except Exception:
            logger.warning("TP1 fill not yet confirmed for %s", symbol)
            return False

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
                # Fail-closed: a partial/empty view must never look like "no SL
                # on exchange" to the watchdog. Callers skip/abort on raise.
                logger.error("fetch_open_orders(%s, %s) failed, aborting order view: %s", ccxt_sym, params, exc)
                raise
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
        return side_str == close_side and otype in ("stop_market", "stopmarket")

    async def _sweep_orphan_orders_on_exchange(
        self,
        exchange: ccxt.binanceusdm,
        mode: str,
        live_map: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Find and cancel all hanging conditional/reduceOnly orders on symbols that currently have ZERO open position."""
        if live_map is None:
            # Propagate fetch failure: never sweep based on an assumed-empty book.
            fetched = await self._fetch_live_positions(exchange)
            if fetched is None:
                raise RuntimeError("拉取币安持仓失败，拒绝基于未知持仓状态清理残留挂单")
            live_map = fetched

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
    ) -> float:
        """Return the desired SL exactly as specified; NEVER silently widen it.

        If price has already breached the stop, raise so the caller closes the
        position instead of parking a wider stop beyond current price."""
        if self._sl_breached(side, desired_sl, ref_price):
            raise RuntimeError(
                f"现价 {ref_price:g} 已越过原止损 {desired_sl:g}（{side}），拒绝放宽止损，应立即平仓"
            )
        return float(exchange.price_to_precision(ccxt_sym, desired_sl))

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
        ref_id: Any = "",
    ) -> tuple[str, str, str, float]:
        close_side = "sell" if side == "LONG" else "buy"
        binance_sym = ccxt_sym.split("/")[0] + "USDT"
        # Raises if fill/mark already breached the stop -> caller emergency-closes.
        actual_sl = self._safe_sl_price(exchange, ccxt_sym, side, sl_px, ref_price)

        # Hard Stop-Loss (closePosition=True): retry SAME price, never widen.
        sl_order = await self._place_sl_order(
            exchange, ccxt_sym, side, qty, actual_sl, ref=ref_id or binance_sym, attempts=3
        )

        if not sl_order.get("id") or str(sl_order.get("status")).lower() in ("rejected", "expired", "canceled"):
            raise RuntimeError("止损单未得到有效确认")
        tp1_id = tp2_id = ""
        try:
            tp1_qty = float(exchange.amount_to_precision(ccxt_sym, qty * settings.risk.tp1_close_ratio))
        except Exception:
            tp1_qty = 0.0
        if tp1_qty > 0 and tp1_qty < qty:
            try:
                tp1_order = await exchange.create_order(
                    ccxt_sym,
                    "TAKE_PROFIT_MARKET",
                    close_side,
                    tp1_qty,
                    None,
                    params={
                        "stopPrice": tp1_px,
                        "reduceOnly": True,
                        "workingType": "MARK_PRICE",
                        "newClientOrderId": self._derived_client_id("tp1", binance_sym, ref_id or binance_sym),
                    },
                )
                tp1_id = str(tp1_order.get("id", ""))
            except Exception as exc:
                logger.warning("TP1 conditional order warning for %s: %s", ccxt_sym, exc)
        # Final TP2 closes remaining position cleanly on exchange
        try:
            tp2_order = await exchange.create_order(
                ccxt_sym,
                "TAKE_PROFIT_MARKET",
                close_side,
                qty,
                None,
                params={
                    "stopPrice": tp2_px,
                    "closePosition": True,
                    "workingType": "MARK_PRICE",
                    "newClientOrderId": self._derived_client_id("tp2", binance_sym, ref_id or binance_sym),
                },
            )
            tp2_id = str(tp2_order.get("id") or "")
        except Exception as exc:
            logger.warning("TP2 conditional order warning for %s: %s", ccxt_sym, exc)
        if not tp1_id or not tp2_id:
            await self._alert_critical(settings, "止盈单未完整确认", [
                f"{binance_sym} 止损已提交，TP1={tp1_id or '未确认'}，TP2={tp2_id or '未确认'}"])
        return str(sl_order["id"]), tp1_id, tp2_id, actual_sl

    async def _fetch_exact_close_pnl(
        self,
        exchange: ccxt.binanceusdm,
        binance_sym: str,
        opened_at: str | None,
        *, closed_at: str | None = None,
    ) -> dict[str, float] | None:
        """Query Binance USD-M Income History for exact realized PnL, commissions, and funding fees."""
        try:
            start_ms = None
            if opened_at:
                dt = datetime.fromisoformat(opened_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                start_ms = int(dt.timestamp() * 1000)
            end_ms = int((datetime.fromisoformat(closed_at) if closed_at else datetime.now(timezone.utc)).timestamp() * 1000)
            params: dict[str, Any] = {"symbol": binance_sym, "limit": 1000, "endTime": end_ms}
            if start_ms:
                params["startTime"] = start_ms
            rows = []
            seen = set()
            for page in range(1, 51):
                batch = await exchange.fapiPrivateGetIncome(dict(params, page=page))
                if not isinstance(batch, list):
                    return None
                before = len(rows)
                for item in batch:
                    when = int(item.get("time") or 0)
                    if start_ms and not start_ms <= when <= end_ms:
                        continue
                    if item.get("symbol") and item["symbol"] != binance_sym:
                        continue
                    if item.get("incomeType") in ("REALIZED_PNL", "COMMISSION", "FUNDING_FEE") and item.get("asset", "USDT") != "USDT":
                        return None  # Cannot add amounts in different currencies.
                    if item.get("tranId") is not None:
                        key = (item["incomeType"], item["tranId"])
                        if key in seen:
                            continue
                        seen.add(key)
                    rows.append(item)
                if len(batch) < params["limit"]:
                    break
                if len(rows) == before:
                    return None
            else:
                return None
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
                    uncertain = False
                    if status not in ("closed", "canceled", "cancelled", "expired"):
                        final = await self._cancel_and_query(exchange, ccxt_sym, ex_id)
                        if final and final["filled"] >= filled_qty:
                            filled_qty = float(final["filled"])
                            fill_px = float(final.get("average") or fill_px)
                        else:
                            uncertain = True
                            await self.db.flag_cancel_unknown(mode, order["symbol"], ex_id)
                            self.block_symbols([order["symbol"]])
                            events.append({"type": "cancel_failed", "symbol": order["symbol"],
                                           "message": "余单撤销未确认，继续核对，禁止重复开仓"})
                    try:
                        sl_id, tp_id, tp2_id, actual_sl = await self._attach_sl_tp_orders(
                            exchange,
                            settings,
                            ccxt_sym,
                            order["side"],
                            filled_qty,
                            float(order["stop_loss"]),
                            float(order["tp1_price"]),
                            float(order["tp2_price"]),
                            ref_price=fill_px,
                            ref_id=f"pending:{order['id']}",
                        )
                    except Exception as sl_exc:
                        logger.error("Limit fill SL attach failed on %s (%s); closing naked position!", ccxt_sym, sl_exc)
                        closed = await self._emergency_close_position(
                            exchange, ccxt_sym, order["side"], filled_qty, ref=f"pending:{order['id']}"
                        )
                        if closed:
                            await self.db.update_pending_order(order["id"], status="CANCELLED")
                            events.append(
                                {
                                    "type": "order_sl_emergency_close",
                                    "symbol": order["symbol"],
                                    "message": f"[{mode.upper()}] {order['symbol']} 限价单成交但硬止损补挂失败，为防裸奔已自动紧急平仓",
                                }
                            )
                        else:
                            # Still naked on exchange: record position for watchdog
                            # tracking and report honestly instead of fake success.
                            await self.db.update_pending_order(order["id"], status="FILLED")
                            try:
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
                                        "stop_loss": float(order["stop_loss"]),
                                        "initial_stop_loss": float(order["stop_loss"]),
                                        "tp1_price": float(order["tp1_price"]),
                                        "tp2_price": float(order["tp2_price"]),
                                        "risk_usdt": float(order["risk_usdt"]),
                                        "rr_ratio": float(order["rr_ratio"]),
                                        "decision_id": order.get("decision_id"),
                                        "exchange_order_id": ex_id,
                                        "exchange_sl_id": "",
                                        "exchange_tp_id": "",
                                        "opened_at": utc_now_iso(),
                                    }
                                )
                            except Exception as db_exc:
                                logger.error("Failed to record naked limit-fill position %s: %s", ccxt_sym, db_exc)
                            await self._alert_critical(
                                settings,
                                f"紧急平仓失败·裸仓 | {order['symbol']}",
                                [
                                    f"[{mode.upper()}] {order['symbol']} 限价单成交后硬止损补挂失败且紧急平仓也失败，"
                                    f"仓位仍在币安裸奔，请立即人工平仓/补挂止损！错误: {sl_exc}"
                                ],
                            )
                            events.append(
                                {
                                    "type": "order_sl_emergency_close_failed",
                                    "symbol": order["symbol"],
                                    "message": f"[{mode.upper()}] {order['symbol']} 限价单成交但硬止损补挂失败且紧急平仓也失败，仓位仍在交易所裸奔，已记录入库并告警，请立即人工处理",
                                }
                            )
                        continue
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
                            "exchange_tp2_id": tp2_id,
                            "opened_at": self._entry_time(ex_order),
                        }
                    )
                    part_tag = "部分成交(余单待核对)" if uncertain else ("部分成交" if status != "closed" else "完全成交")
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
                    if not await self._retire_unfilled(exchange, ccxt_sym, order):
                        events.append({"type": "cancel_failed", "symbol": order["symbol"],
                                       "message": "限价单到期但撤单未确认，保留挂单等待对账"})
                        continue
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
                        if not await self._retire_unfilled(exchange, ccxt_sym, order):
                            events.append({"type": "cancel_failed", "symbol": order["symbol"],
                                           "message": "价格偏离但撤单未确认，保留挂单等待对账"})
                            continue
                        events.append(
                            {
                                "type": "order_runaway_cancelled",
                                "symbol": order["symbol"],
                                "message": f"[{mode.upper()}] {order['symbol']} 行情已踏空冲至 {live_px:g}（逼近 TP1={tp1_px:g}），自动撤单防止高位回调接飞刀",
                            }
                        )

            # 2. Fetch live Binance positions (used for both open-position reconciliation & orphan order sweep)
            # P0-6: a fetch exception is NEVER an empty book; skip every
            # reconciliation action (no order cancels, no DB closes, no sweep).
            open_pos = await self.db.get_open_positions(mode)
            live_map: dict[str, dict[str, Any]] = {}
            if open_pos or need_orphan_sweep:
                fetched = await self._fetch_live_positions_confirmed(exchange, len(open_pos))
                if fetched is None:
                    events.append(
                        {
                            "type": "position_fetch_failed",
                            "symbol": open_pos[0]["symbol"] if open_pos else "",
                            "message": f"[{mode.upper()}] 拉取币安持仓失败，已跳过本轮对账（不撤单、不标记平仓），等待下轮重试",
                        }
                    )
                    return events
                live_map = fetched

            for pos in open_pos:
                sym = pos["symbol"]
                ccxt_sym = self._to_ccxt_symbol(sym)
                live = live_map.get(sym)

                if not live:
                    # Position closed on exchange (SL or TP2 filled, or manual close on Binance App)
                    # Confirm each missing symbol separately, including same-size book rotations.
                    if not await self._confirmed_flat(exchange, ccxt_sym):
                        events.append({"type": "position_fetch_failed", "symbol": sym,
                                       "message": f"{sym} 未能确认平仓，保留保护单和持仓记录"})
                        continue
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
                        settlement_status="income" if exact is not None else "estimated",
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
                watchdog_handled_close = False
                try:
                    open_orders = await self._fetch_all_open_orders(exchange, ccxt_sym)
                    close_side = "sell" if pos["side"] == "LONG" else "buy"
                    sl_orders = [o for o in open_orders if self._covers_position(
                        o, close_side, live_qty, float(pos["stop_loss"]))]
                    tp_orders = [o for o in open_orders if self._is_tp_order(o, close_side)]
                    active_tp = {str(o.get("id")) for o in tp_orders}
                    missing = [name for name, key in (("TP1", "exchange_tp_id"), ("TP2", "exchange_tp2_id"))
                               if not (name == "TP1" and pos["tp1_hit"]) and str(pos.get(key)) not in active_tp]
                    if missing:
                        events.append(
                            {
                                "type": "missing_tp_warning",
                                "symbol": sym,
                                "message": f"[{mode.upper()}] {sym} 未确认止盈单 {', '.join(missing)}，请核查",
                            }
                        )
                    if not sl_orders and mark_px > 0:
                        orig_sl = float(pos["stop_loss"])
                        if self._sl_breached(pos["side"], orig_sl, mark_px):
                            # Price already crossed the ORIGINAL stop: close now.
                            # Never park a wider SL beyond current price.
                            watchdog_handled_close = True
                            closed = await self._emergency_close_position(
                                exchange, ccxt_sym, pos["side"], live_qty, ref=f"pos:{pos['id']}"
                            )
                            if closed:
                                await self._settle_emergency(exchange, pos, settings, mode, "现价已越过原止损且止损单缺失，看门狗紧急平仓", mark_px)
                                live_map.pop(sym, None)
                                events.append(
                                    {
                                        "type": "sl_breach_emergency_close",
                                        "symbol": sym,
                                        "position_id": pos["id"],
                                        "message": f"[{mode.upper()}] 安全守护：{sym} 现价 {mark_px:g} 已越过原止损 {orig_sl:g} 且硬止损单缺失，已紧急市价平仓（未放宽止损）",
                                    }
                                )
                            else:
                                await self._alert_critical(
                                    settings,
                                    f"紧急平仓失败·裸仓 | {sym}",
                                    [
                                        f"[{mode.upper()}] {sym} 现价 {mark_px:g} 已越过原止损 {orig_sl:g}、硬止损单缺失，"
                                        "且紧急平仓也失败，仓位仍在币安裸奔，请立即人工平仓！"
                                    ],
                                )
                                events.append(
                                    {
                                        "type": "sl_breach_emergency_close_failed",
                                        "symbol": sym,
                                        "position_id": pos["id"],
                                        "message": f"[{mode.upper()}] {sym} 现价已越过原止损且止损单缺失，紧急平仓也失败，仓位仍在交易所裸奔，已告警请立即人工处理",
                                    }
                                )
                        else:
                            # Reattach at the ORIGINAL stop price exactly; on
                            # repeated failure emergency-close instead of widening.
                            try:
                                new_sl = await self._place_sl_order(
                                    exchange,
                                    ccxt_sym,
                                    pos["side"],
                                    live_qty,
                                    orig_sl,
                                    ref=f"pos:{pos['id']}:{orig_sl}",
                                    attempts=3,
                                )
                            except Exception as reattach_exc:
                                watchdog_handled_close = True
                                closed = await self._emergency_close_position(
                                    exchange, ccxt_sym, pos["side"], live_qty, ref=f"pos:{pos['id']}"
                                )
                                if closed:
                                    await self._settle_emergency(exchange, pos, settings, mode, "硬止损补挂失败，看门狗紧急平仓", mark_px)
                                    live_map.pop(sym, None)
                                    events.append(
                                        {
                                            "type": "sl_reattach_failed_emergency_close",
                                            "symbol": sym,
                                            "position_id": pos["id"],
                                            "message": f"[{mode.upper()}] {sym} 硬止损补挂失败（{reattach_exc}），已紧急市价平仓避免裸奔",
                                        }
                                    )
                                else:
                                    await self._alert_critical(
                                        settings,
                                        f"紧急平仓失败·裸仓 | {sym}",
                                        [
                                            f"[{mode.upper()}] {sym} 硬止损补挂失败且紧急平仓也失败，仓位仍在币安裸奔，"
                                            f"请立即人工平仓/补挂止损！错误: {reattach_exc}"
                                        ],
                                    )
                                    events.append(
                                        {
                                            "type": "sl_reattach_failed_emergency_close_failed",
                                            "symbol": sym,
                                            "position_id": pos["id"],
                                            "message": f"[{mode.upper()}] {sym} 硬止损补挂失败且紧急平仓也失败，仓位仍在交易所裸奔，已告警请立即人工处理",
                                        }
                                    )
                            else:
                                await self.db.update_position(
                                    pos["id"],
                                    exchange_sl_id=str(new_sl.get("id", "")),
                                )
                                pos["exchange_sl_id"] = str(new_sl.get("id", ""))
                                events.append(
                                    {
                                        "type": "sl_reattached",
                                        "symbol": sym,
                                        "message": f"[{mode.upper()}] 安全守护：检测到 {sym} 币安硬止损单缺失，已按原止损价自动补挂 STOP_MARKET @ {orig_sl:g}",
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
                    logger.error("Missing SL watchdog check failed for %s: %s", sym, wd_exc)
                    events.append(
                        {
                            "type": "sl_watchdog_error",
                            "symbol": sym,
                            "message": f"[{mode.upper()}] {sym} 硬止损看门狗检查失败（{wd_exc}），本轮未确认止损保护状态，请核查",
                        }
                    )
                if watchdog_handled_close:
                    continue

                # Detect TP1 partial fill -> move exchange-side SL to breakeven automatically
                if (
                    not pos["tp1_hit"]
                    and live_qty < float(pos["quantity"])
                    and await self._tp1_filled(exchange, ccxt_sym, pos)
                ):
                    if not settings.risk.auto_breakeven_after_tp1:
                        await self.db.update_position(pos["id"], tp1_hit=1, remaining_qty=live_qty,
                                                      mark_price=mark_px, peak_price=peak_px,
                                                      unrealized_pnl=round(unreal, 4))
                        continue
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
                            new_sl = await self._place_sl_order(
                                exchange, ccxt_sym, pos["side"], live_qty, be_px,
                                ref=f"pos:{pos['id']}:be:{be_px}", attempts=2,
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
                        await self._reattach_fallback_sl(exchange, ccxt_sym, pos, close_side, live_qty, cur_sl, mark_px, settings=settings, mode=mode, events=events)
                        refreshed = await self.db.get_position(pos["id"])
                        if refreshed is None or refreshed["status"] != "OPEN":
                            live_map.pop(sym, None)
                            continue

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
                                tr_sl = await self._place_sl_order(
                                    exchange, ccxt_sym, pos["side"], live_qty, trail_px,
                                    ref=f"pos:{pos['id']}:trail:{trail_px}", attempts=2,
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
                                await self._reattach_fallback_sl(exchange, ccxt_sym, pos, close_side, live_qty, cur_sl, mark_px, settings=settings, mode=mode, events=events)
                                refreshed = await self.db.get_position(pos["id"])
                                if refreshed is None or refreshed["status"] != "OPEN":
                                    live_map.pop(sym, None)
                                    continue

                await self.db.update_position(
                    pos["id"],
                    remaining_qty=live_qty,
                    mark_price=mark_px,
                    peak_price=peak_px,
                    unrealized_pnl=round(unreal, 4),
                )

            # 2B. Bidirectional reconciliation (Exchange -> DB): adopt any unknown live position & attach emergency SL!
            tracked_syms = {p["symbol"] for p in await self.db.get_open_positions(mode)}
            for raw_sym, live in list(live_map.items()):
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
                adopt_closed = False
                adopt_close_failed = False
                try:
                    existing_orders = await self._fetch_all_open_orders(exchange, ccxt_sym)
                    existing_sls = [o for o in existing_orders if self._covers_position(o, close_side, ex_qty)]
                    if existing_sls:
                        sl_id_adopted = str(existing_sls[0].get("id") or "")
                        first_sl = existing_sls[0]
                        em_sl = float(first_sl.get("stopPrice") or first_sl.get("triggerPrice") or
                                      first_sl.get("info", {}).get("triggerPrice") or
                                      first_sl.get("info", {}).get("stopPrice") or em_sl)
                    elif mark_px > 0:
                        if self._sl_breached(ex_side, em_sl, mark_px):
                            raise RuntimeError(
                                f"现价 {mark_px:g} 已越过收编止损 {em_sl:g}，拒绝放宽止损"
                            )
                        em_sl = float(exchange.price_to_precision(ccxt_sym, em_sl))
                        sl_ord = await self._place_sl_order(
                            exchange, ccxt_sym, ex_side, ex_qty, em_sl,
                            ref=f"adopt:{raw_sym}:{entry_px}:{ex_qty}", attempts=3,
                        )
                        sl_id_adopted = str(sl_ord.get("id", ""))
                except Exception as adopt_exc:
                    logger.error("Emergency SL attach for adopted position %s failed: %s; emergency closing", raw_sym, adopt_exc)
                    adopt_closed = await self._emergency_close_position(
                        exchange, ccxt_sym, ex_side, ex_qty, ref=f"adopt:{raw_sym}:{entry_px}"
                    )
                    adopt_close_failed = not adopt_closed
                    if adopt_close_failed:
                        await self._alert_critical(
                            settings,
                            f"紧急平仓失败·裸仓 | {raw_sym}",
                            [
                                f"[{mode.upper()}] 交易所未知仓位 {raw_sym} {ex_side} qty={ex_qty:g} 收编补挂止损失败"
                                f"且紧急平仓也失败，仓位仍在币安裸奔，请立即人工平仓/补挂止损！错误: {adopt_exc}"
                            ],
                        )
                if adopt_closed:
                    live_map.pop(raw_sym, None)
                    events.append(
                        {
                            "type": "orphan_position_emergency_closed",
                            "symbol": raw_sym,
                            "message": f"[{mode.upper()}] 双向对账：发现交易所未知仓位 {raw_sym} {ex_side} qty={ex_qty:g}，补挂止损失败/现价已越止损，已紧急市价平仓（未放宽止损）",
                        }
                    )
                    continue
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
                if adopt_close_failed:
                    msg = f"[{mode.upper()}] 双向对账告警：交易所未知裸仓 {raw_sym} {ex_side} qty={ex_qty:g} @ {entry_px:g} 已收编入库，但止损补挂与紧急平仓均失败，仓位仍裸奔，已告警请立即人工处理"
                    events.append({"type": "orphan_position_adopted_unprotected", "symbol": raw_sym, "message": msg})
                else:
                    msg = f"[{mode.upper()}] 双向对账告警：发现交易所未知裸仓 {raw_sym} {ex_side} qty={ex_qty:g} @ {entry_px:g}，已自动收编入库并保护止损 SL={em_sl:g}"
                    events.append({"type": "orphan_position_adopted", "symbol": raw_sym, "message": msg})
                logger.error(msg)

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
        settings: AppSettings | None = None,
        mode: str = "",
        events: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Rollback guard after a failed SL replacement: restore the OLD stop at
        exactly the same price; if price already breached it or reattach keeps
        failing, emergency-close. Never leaves the position silently unprotected.
        Returns True when protected (or closed), False when still naked."""
        sym = pos["symbol"]
        try:
            open_now = await self._fetch_all_open_orders(exchange, ccxt_sym)
            if any(self._covers_position(o, close_side, qty, desired_sl) for o in open_now):
                return True
            if self._sl_breached(pos["side"], desired_sl, mark_px):
                raise RuntimeError(f"现价 {mark_px:g} 已越过原止损 {desired_sl:g}，拒绝放宽止损")
            fb_order = await self._place_sl_order(
                exchange, ccxt_sym, pos["side"], qty, desired_sl,
                ref=f"pos:{pos['id']}:rollback:{desired_sl}", attempts=3,
            )
            await self.db.update_position(pos["id"], exchange_sl_id=str(fb_order.get("id", "")))
            if events is not None:
                events.append(
                    {
                        "type": "sl_rollback_restored",
                        "symbol": sym,
                        "message": f"[{mode.upper()}] {sym} 止损替换失败，已按原价恢复硬止损 SL={desired_sl:g}",
                    }
                )
            return True
        except Exception as exc:
            logger.error("Fallback SL reattach failed for %s (%s); emergency closing", ccxt_sym, exc)
            closed = await self._emergency_close_position(
                exchange, ccxt_sym, pos["side"], qty, ref=f"pos:{pos['id']}"
            )
            if closed:
                await self._settle_emergency(exchange, pos, settings, mode, "止损替换/恢复失败，紧急平仓", mark_px)
                if events is not None:
                    events.append(
                        {
                            "type": "sl_rollback_failed_emergency_close",
                            "symbol": sym,
                            "message": f"[{mode.upper()}] {sym} 止损恢复失败（{exc}），已紧急市价平仓避免裸奔",
                        }
                    )
                return True
            await self._alert_critical(
                settings,
                f"紧急平仓失败·裸仓 | {sym}",
                [
                    f"[{mode.upper()}] {sym} 止损恢复失败且紧急平仓也失败，仓位仍在币安裸奔，"
                    f"请立即人工平仓/补挂止损！错误: {exc}"
                ],
            )
            if events is not None:
                events.append(
                    {
                        "type": "sl_rollback_failed_emergency_close_failed",
                        "symbol": sym,
                        "message": f"[{mode.upper()}] {sym} 止损恢复失败且紧急平仓也失败，仓位仍在交易所裸奔，已告警请立即人工处理",
                    }
                )
            return False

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
            db_open = await self.db.get_open_positions(mode)
            fetched = await self._fetch_live_positions_confirmed(exchange, len(db_open))
            if fetched is None:
                raise RuntimeError("拉取币安持仓失败，拒绝基于未知持仓状态清理残留挂单（未做任何撤销）")
            live_map = fetched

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

    async def _settle_emergency(self, exchange, row, settings, mode, reason, mark=None):
        closed_at = utc_now_iso()
        exact = await self._fetch_exact_close_pnl(exchange, row["symbol"], row.get("opened_at"), closed_at=closed_at)
        price = float(mark or row["mark_price"] or row["entry_price"])
        qty = float(row["remaining_qty"])
        gross = (price - float(row["entry_price"])) * qty * (1 if row["side"] == "LONG" else -1)
        amounts = exact or dict(realized_pnl=round(float(row["realized_pnl"]) + gross, 4),
                                fees_paid=row["fees_paid"], funding_paid=row["funding_paid"])
        net = amounts["realized_pnl"] - amounts["funding_paid"]
        await self.db.update_position(row["id"], status="CLOSED", close_reason=reason, mark_price=price,
                                      remaining_qty=0.0, unrealized_pnl=0.0, closed_at=closed_at,
                                      settlement_status="income" if exact else "estimated", **amounts)
        if settings is not None:
            await self._record_live_loss_cooldown(settings, mode, net, bool(row.get("breakeven_moved")))
        if not exact:
            await self.db.log_event("WARN", "ACCOUNTING", f"{row['symbol']} 紧急退出金额暂估，需核对成交明细")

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

    @staticmethod
    async def _confirmed_flat(exchange, symbol: str) -> bool:
        try:
            rows = await exchange.fetch_positions([symbol])
            return isinstance(rows, list) and all(float(p["contracts"]) == 0 for p in rows)
        except Exception as exc:
            logger.warning("Cannot verify flat %s (%s)", symbol, type(exc).__name__)
            return False

    async def _close_symbol_on_exchange(
        self,
        exchange: ccxt.binanceusdm,
        mode: str,
        binance_sym: str,
        reason: str = "交易所平仓",
        settings: AppSettings | None = None,
    ) -> dict[str, Any]:
        ccxt_sym = self._to_ccxt_symbol(binance_sym)
        # Fetch first (exception propagates: never assume flat). Cancel regular
        # entry orders, but keep conditional SL/TP until the close is confirmed
        # so a failed close does not strip protection.
        positions = await exchange.fetch_positions([ccxt_sym])
        if not isinstance(positions, list) or sum(float(p["contracts"]) != 0 for p in positions) > 1:
            raise RuntimeError("持仓状态不明或双向持仓，保留保护单并停止单币平仓")
        db_rows = [r for r in await self.db.get_open_positions(mode) if r["symbol"] == binance_sym]
        close_ref = f"pos:{db_rows[0]['id']}" if db_rows else f"close:{mode}:{binance_sym}"
        try:
            await exchange.cancel_all_orders(ccxt_sym)
        except Exception as exc:
            logger.debug("cancel_all_orders(regular) before close %s: %s", ccxt_sym, exc)
        closed_any = False
        fill_px = 0.0
        for p in positions:
            contracts = abs(float(p.get("contracts") or 0.0))
            if contracts > 0:
                close_side = "sell" if p.get("side") == "long" else "buy"
                client_id = self._derived_client_id("cls", binance_sym, close_ref)
                try:
                    ord_res = await exchange.create_order(
                        ccxt_sym,
                        "market",
                        close_side,
                        contracts,
                        params={"reduceOnly": True, "newClientOrderId": client_id},
                    )
                except Exception as close_exc:
                    recovered, _ = await self._fetch_order_by_client_id(exchange, ccxt_sym, client_id)
                    if recovered is None or (
                        float(recovered.get("filled") or 0.0) <= 0
                        and str(recovered.get("status", "")).lower() != "closed"
                    ):
                        await self._alert_critical(
                            settings,
                            f"平仓失败 | {binance_sym}",
                            [
                                f"[{mode.upper()}] {binance_sym} 市价平仓失败且按 clientOrderId 查询未确认成交，"
                                f"仓位可能仍在币安（止损单未撤销），请立即人工核查！错误: {close_exc}"
                            ],
                        )
                        raise RuntimeError(
                            f"{binance_sym} 平仓失败且未确认成交，仓位可能仍在交易所，已告警请人工核查: {close_exc}"
                        ) from close_exc
                    ord_res = recovered
                fill_px = float(ord_res.get("average") or ord_res.get("price") or p.get("markPrice") or 0.0)
                closed_any = True
        if not await self._confirmed_flat(exchange, ccxt_sym):
            await self._alert_critical(settings, f"平仓待确认 | {binance_sym}", [
                "存在余仓或无法查询，未清除保护单，等待下一轮对账。"])
            raise RuntimeError(f"{binance_sym} 未能确认仓位归零，保留保护单和持仓记录")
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
                    settlement_status="income" if exact is not None else "estimated",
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
        if closed_any:
            summary = f"[{mode.upper()}] 已市价平仓并彻底撤销 {binance_sym} 全部普通与条件挂单（{reason}）"
        elif closed_ids:
            summary = f"[{mode.upper()}] {binance_sym} 交易所已无持仓，已将本地记录标记平仓并撤销残留挂单（{reason}）"
        else:
            summary = f"[{mode.upper()}] {binance_sym} 交易所与本地均无持仓，未执行平仓（{reason}）"
        return {
            "status": "closed" if closed_any else "ignored",
            "position_ids": closed_ids,
            "lesson_ids": lesson_ids,
            "summary": summary,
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
        """Replace exchange-side STOP_MARKET with a strictly tighter stop-loss.

        Never widens. If placing the new SL fails, roll back to the OLD stop at
        exactly the same price; if rollback also fails, emergency-close. The
        position is never left silently unprotected."""
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ccxt_sym = self._to_ccxt_symbol(pos["symbol"])
            sl_px = float(exchange.price_to_precision(ccxt_sym, new_sl))
            old_sl = float(pos["stop_loss"])
            if (pos["side"] == "LONG" and sl_px < old_sl) or (pos["side"] == "SHORT" and sl_px > old_sl):
                raise RuntimeError(
                    f"拒绝放宽止损：{pos['symbol']} 现止损 {old_sl:g}，目标 {sl_px:g} 为更宽止损，未做任何修改"
                )
            if sl_px == old_sl:
                return {
                    "status": "unchanged",
                    "stop_loss": sl_px,
                    "summary": f"[{mode.upper()}] {pos['symbol']} 硬止损已在 {sl_px:g}，无需修改",
                }
            close_side = "sell" if pos["side"] == "LONG" else "buy"
            qty = float(pos.get("remaining_qty") or pos["quantity"])
            await self._cancel_existing_sl_orders(exchange, ccxt_sym, close_side, pos.get("exchange_sl_id"))
            try:
                sl_order = await self._place_sl_order(
                    exchange, ccxt_sym, pos["side"], qty, sl_px,
                    ref=f"pos:{pos['id']}:upd:{sl_px}", attempts=2,
                )
            except Exception as upd_exc:
                # Rollback: restore old SL at exactly the same price.
                try:
                    rb_order = await self._place_sl_order(
                        exchange, ccxt_sym, pos["side"], qty, old_sl,
                        ref=f"pos:{pos['id']}:rollback:{old_sl}", attempts=3,
                    )
                except Exception as rb_exc:
                    closed = await self._emergency_close_position(
                        exchange, ccxt_sym, pos["side"], qty, ref=f"pos:{pos['id']}"
                    )
                    if closed:
                        await self._settle_emergency(exchange, pos, settings, mode, "止损更新与回滚均失败，紧急平仓")
                        raise RuntimeError(
                            f"{pos['symbol']} 新止损 {sl_px:g} 挂单失败且回滚原止损 {old_sl:g} 也失败，"
                            f"已紧急市价平仓避免裸奔: {rb_exc}"
                        ) from rb_exc
                    await self._alert_critical(
                        settings,
                        f"紧急平仓失败·裸仓 | {pos['symbol']}",
                        [
                            f"[{mode.upper()}] {pos['symbol']} 止损更新失败、回滚原止损失败、紧急平仓也失败，"
                            f"仓位仍在币安裸奔，请立即人工平仓/补挂止损！错误: {rb_exc}"
                        ],
                    )
                    raise RuntimeError(
                        f"{pos['symbol']} 止损更新、回滚与紧急平仓均失败，仓位仍在交易所裸奔，"
                        f"已告警请立即人工处理: {rb_exc}"
                    ) from rb_exc
                await self.db.update_position(pos["id"], exchange_sl_id=str(rb_order.get("id", "")))
                raise RuntimeError(
                    f"{pos['symbol']} 新止损 {sl_px:g} 挂单失败，已按原价恢复硬止损 SL={old_sl:g}（仓位仍受保护）: {upd_exc}"
                ) from upd_exc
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
        """Cancel a resting limit order on Binance and mark it CANCELLED locally
        only after the cancel is confirmed; otherwise leave it PENDING and raise."""
        exchange = self._create_exchange(settings, mode)
        try:
            await exchange.load_markets()
            ccxt_sym = self._to_ccxt_symbol(order["symbol"])
            ex_id = order.get("exchange_order_id")
            if not await self._retire_unfilled(exchange, ccxt_sym, order, status="CANCELLED"):
                raise RuntimeError(f"{order['symbol']} 已有成交或撤单未确认，本地记录保持 PENDING 等待对账")
            return {
                "status": "cancelled",
                "order_id": order["id"],
                "summary": f"[{mode.upper()}] 已在币安撤销 {order['symbol']} 限价挂单 (#{order['id']})",
            }
        finally:
            await exchange.close()

    async def emergency_close_all(self, settings: AppSettings, mode: str) -> list[dict[str, Any]]:
        """Close every exchange position + cancel entry limit orders.

        Per-symbol isolation: one failure never aborts the rest. Failed symbols
        keep their DB record OPEN and their conditional SL orders untouched, and
        are reported as explicit error entries (no fake success)."""
        exchange = self._create_exchange(settings, mode)
        results: list[dict[str, Any]] = []
        failed_syms: set[str] = set()
        try:
            await exchange.load_markets()
            db_open = await self.db.get_open_positions(mode)
            live_map = await self._fetch_live_positions_confirmed(exchange, len(db_open))
            if live_map is None:
                await self._alert_critical(
                    settings,
                    "紧急全平失败·持仓未知",
                    [f"[{mode.upper()}] 拉取币安持仓失败，无法确认需平仓仓位，未标记任何本地持仓为已平，请立即人工核查币安持仓！"],
                )
                results.append({"symbol": "ALL", "closed_qty": 0.0, "error": "fetch_positions failed; position state unknown"})
                live_map = {}
                positions_unknown = True
            else:
                positions_unknown = False

            # 1. Close positions one by one (entry orders cancelled first inside
            #    the helper; conditional SL kept until close is confirmed).
            for raw_sym, ep in list(live_map.items()):
                contracts = abs(float(ep.get("contracts") or 0.0))
                if contracts <= 0:
                    continue
                ccxt_sym = self._to_ccxt_symbol(raw_sym)
                side = "LONG" if ep.get("side") == "long" else "SHORT"
                db_row = next((r for r in db_open if r["symbol"] == raw_sym), None)
                ref = f"pos:{db_row['id']}" if db_row else f"emall:{mode}:{raw_sym}"
                try:
                    closed = await self._emergency_close_position(
                        exchange, ccxt_sym, side, contracts, ref=ref
                    )
                except Exception as exc:
                    closed = False
                    logger.error("Emergency close-all failed for %s: %s", raw_sym, exc)
                if closed:
                    results.append({"symbol": ccxt_sym, "closed_qty": contracts})
                else:
                    failed_syms.add(raw_sym)
                    results.append(
                        {
                            "symbol": ccxt_sym,
                            "closed_qty": 0.0,
                            "error": "emergency close unconfirmed; position may still be open",
                        }
                    )

            # 2. Cancel entry limit orders: DB pending orders first (confirmed
            #    per order), then any remaining account-wide non-reduceOnly
            #    regular open orders.
            cancelled_order_ids: set[tuple[str, str]] = set()
            for o in await self.db.get_pending_orders(mode):
                ccxt_sym = self._to_ccxt_symbol(o["symbol"])
                ex_id = str(o.get("exchange_order_id") or "")
                try:
                    if not await self._retire_unfilled(exchange, ccxt_sym, o, status="CANCELLED"):
                        raise RuntimeError("撤单未确认或已有成交，保留挂单等待对账")
                    cancelled_order_ids.add((o["symbol"], ex_id))
                    results.append({"symbol": ccxt_sym, "cancelled_pending_order_id": o["id"]})
                except Exception as exc:
                    logger.error("Emergency cancel pending order %s failed: %s", o["id"], exc)
                    results.append(
                        {
                            "symbol": ccxt_sym,
                            "cancelled_pending_order_id": o["id"],
                            "error": f"cancel entry limit order failed: {exc}",
                        }
                    )
            try:
                raw_open = await exchange.fapiPrivateGetOpenOrders({})
                for ro in raw_open if isinstance(raw_open, list) else []:
                    sym = str(ro.get("symbol") or "").upper()
                    oid = ro.get("orderId")
                    if not sym or oid is None or (sym, str(oid)) in cancelled_order_ids:
                        continue
                    is_reduce = str(ro.get("reduceOnly", "")).lower() == "true" or ro.get("reduceOnly") is True
                    is_close_pos = str(ro.get("closePosition", "")).lower() == "true" or ro.get("closePosition") is True
                    otype = str(ro.get("type") or "").upper()
                    if is_reduce or is_close_pos or "STOP" in otype or "TAKE_PROFIT" in otype:
                        continue  # conditional/exit orders handled by orphan sweep below
                    try:
                        await exchange.fapiPrivateDeleteOrder({"symbol": sym, "orderId": oid})
                        results.append({"symbol": sym, "cancelled_entry_order_id": str(oid)})
                    except Exception as exc:
                        logger.error("Emergency cancel entry order %s on %s failed: %s", oid, sym, exc)
                        results.append(
                            {"symbol": sym, "cancelled_entry_order_id": str(oid), "error": f"cancel failed: {exc}"}
                        )
            except Exception as exc:
                logger.warning("Account-wide entry-order cancel skipped: %s", exc)
                results.append({"symbol": "ALL", "error": f"account-wide entry order sweep failed: {exc}"})

            # Orders can fill during a close-all. Re-check the whole book before cleanup.
            if not positions_unknown:
                final = await self._fetch_live_positions_confirmed(exchange, len(failed_syms))
                if final is None:
                    positions_unknown = True
                    results.append({"symbol": "ALL", "error": "最终持仓未知，需人工核查"})
                else:
                    for sym in final:
                        if sym not in failed_syms:
                            results.append({"symbol": sym, "error": "最终复查仍有仓位"})
                        failed_syms.add(sym)
                    live_map.update(final)
            try:
                remaining_entries = await exchange.fapiPrivateGetOpenOrders({})
                if not isinstance(remaining_entries, list):
                    raise ValueError("invalid final order snapshot")
                for entry in remaining_entries:
                    if not any(str(entry.get(k)).lower() == "true" for k in ("reduceOnly", "closePosition")):
                        results.append({"symbol": entry.get("symbol"), "error": "最终复查仍有挂单"})
            except Exception:
                results.append({"symbol": "ALL", "error": "无法核实剩余挂单"})
            #    symbols whose close failed (their SL is the last protection).
            if not positions_unknown:
                remaining_map = {s: live_map[s] for s in failed_syms if s in live_map}
                try:
                    await self._sweep_orphan_orders_on_exchange(exchange, mode, live_map=remaining_map)
                except Exception as exc:
                    logger.error("Emergency orphan sweep failed: %s", exc)
                    results.append({"symbol": "ALL", "error": f"orphan order sweep failed: {exc}"})

            # 4. DB bookkeeping only for confirmed outcomes.
            if not positions_unknown:
                for row in await self.db.get_open_positions(mode):
                    if row["symbol"] in failed_syms:
                        continue
                    try:
                        await self._settle_emergency(exchange, row, settings, mode, "紧急全平")
                    except Exception as exc:
                        results.append({"symbol": row["symbol"], "error": f"平仓结算待核对 {type(exc).__name__}"})

            if failed_syms or positions_unknown:
                await self._alert_critical(
                    settings,
                    "紧急全平部分失败",
                    [
                        f"[{mode.upper()}] 紧急全平未完全成功，失败/未知币种: "
                        f"{', '.join(sorted(failed_syms)) or '持仓状态未知'}，相关仓位可能仍在币安，"
                        "本地记录保持 OPEN、止损单未撤销，请立即人工核查！"
                    ],
                )
            return results
        finally:
            await exchange.close()

    # ---- Startup recovery of pending order intents (P0-1) ----
    RECOVERABLE_INTENT_STATUSES = [
        "PENDING_SUBMIT",
        "FILLED_ATTACHING_SL",
        "PENDING_LIMIT",
        "UNKNOWN_SUBMIT",
        "SL_FAILED_EMERGENCY_CLOSE_FAILED",
        "CANCEL_UNKNOWN",
    ]

    async def recover_pending_intents(
        self, settings: AppSettings, mode: str
    ) -> list[dict[str, Any]]:
        """Reconcile every non-terminal order intent against the exchange.

        filled -> ensure SL + DB position record; resting limit -> ensure DB
        pending record; definitively not found -> FAILED; unknown -> alert and
        block new entries for that symbol until a later recovery resolves it."""
        intents = await self.db.get_order_intents(
            mode, limit=-1, statuses=self.RECOVERABLE_INTENT_STATUSES
        )
        if not intents:
            return []
        exchange = self._create_exchange(settings, mode)
        events: list[dict[str, Any]] = []
        try:
            await exchange.load_markets()
            still_unknown = set()
            for intent in intents:
                try:
                    ev = await self._recover_one_intent(exchange, settings, mode, intent)
                except Exception as exc:
                    logger.error("Intent recovery failed for %s: %s", intent.get("client_order_id"), exc)
                    self._unresolved_symbols.add(str(intent["symbol"]).upper())
                    ev = {
                        "type": "intent_recovery_unknown",
                        "symbol": intent["symbol"],
                        "message": f"[{mode.upper()}] 下单意图 {intent['client_order_id']} 恢复对账异常（{exc}），已禁止 {intent['symbol']} 新开仓，请人工核查",
                    }
                if ev:
                    events.append(ev)
                    if ev["type"] in ("intent_recovery_unknown", "intent_recovery_emergency_close_failed"):
                        still_unknown.add(intent["symbol"])
            self.block_symbols(still_unknown)
            return events
        finally:
            await exchange.close()

    async def _recover_one_intent(
        self,
        exchange: ccxt.binanceusdm,
        settings: AppSettings,
        mode: str,
        intent: dict[str, Any],
    ) -> dict[str, Any] | None:
        client_order_id = intent["client_order_id"]
        symbol = intent["symbol"]
        side = intent["side"]
        payload = intent.get("payload") or {}
        ccxt_sym = self._to_ccxt_symbol(symbol)
        order, not_found = await self._fetch_order_by_client_id(exchange, ccxt_sym, client_order_id)

        if order is None and not_found:
            if intent["status"] in ("CANCEL_UNKNOWN", "SL_FAILED_EMERGENCY_CLOSE_FAILED"):
                # Entry order vanished from query but a naked position was
                # recorded; do not declare victory without position check.
                live_map = await self._fetch_live_positions(exchange)
                if live_map is None or symbol in live_map:
                    self._unresolved_symbols.add(symbol.upper())
                    return {
                        "type": "intent_recovery_unknown",
                        "symbol": symbol,
                        "message": f"[{mode.upper()}] 意图 {client_order_id} 入场单查询不到但 {symbol} 持仓状态未确认，已禁止新开仓，请人工核查",
                    }
            await self.db.update_order_intent(client_order_id, "FAILED", error_msg="recovery: order not found on exchange")
            self._unresolved_symbols.discard(symbol.upper())
            return {
                "type": "intent_recovery_not_found",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 在币安不存在，已标记 FAILED，{symbol} 可正常开仓",
            }
        if order is None:
            if intent["status"] != "CANCEL_UNKNOWN":
                await self.db.update_order_intent(client_order_id, "UNKNOWN_SUBMIT", error_msg="recovery: exchange state unknown")
            self._unresolved_symbols.add(symbol.upper())
            return {
                "type": "intent_recovery_unknown",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 交易所状态未知，已禁止 {symbol} 新开仓并告警，请人工核查币安持仓/挂单",
            }

        status = str(order.get("status", "")).lower()
        filled = float(order.get("filled") or 0.0)
        ex_oid = str(order.get("id", ""))
        if status in ("canceled", "cancelled", "expired", "rejected") and filled <= 0:
            await self.db.update_order_intent(client_order_id, "FAILED", exchange_order_id=ex_oid, error_msg=f"recovery: order {status}")
            self._unresolved_symbols.discard(symbol.upper())
            return {
                "type": "intent_recovery_not_found",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 订单已{status}未成交，已标记 FAILED",
            }

        if filled <= 0 and status != "closed":
            # Resting limit order: ensure a DB pending record exists for sync.
            await self.db.update_order_intent(client_order_id, "PENDING_LIMIT", exchange_order_id=ex_oid)
            pending = await self.db.get_pending_orders(mode)
            if not any(str(o.get("exchange_order_id") or "") == ex_oid for o in pending):
                now = datetime.now(timezone.utc)
                qty = float(payload.get("quantity") or order.get("amount") or 0.0)
                limit_px = float(payload.get("entry_price") or order.get("price") or 0.0)
                lev = float(payload.get("leverage") or 1.0)
                await self.db.create_pending_order(
                    {
                        "mode": mode,
                        "symbol": symbol,
                        "side": side,
                        "strategy": payload.get("strategy") or "RECOVERED_INTENT",
                        "regime": payload.get("regime") or "UNKNOWN",
                        "order_type": "LIMIT",
                        "status": "PENDING",
                        "limit_price": limit_px,
                        "quantity": qty,
                        "notional_usdt": float(payload.get("notional_usdt") or round(qty * limit_px, 2)),
                        "margin_usdt": float(payload.get("margin_usdt") or round(qty * limit_px / max(lev, 1.0), 2)),
                        "leverage": lev,
                        "stop_loss": float(payload.get("stop_loss") or 0.0),
                        "tp1_price": float(payload.get("tp1_price") or 0.0),
                        "tp2_price": float(payload.get("tp2_price") or 0.0),
                        "risk_usdt": float(payload.get("risk_usdt") or 0.0),
                        "rr_ratio": float(payload.get("rr_ratio") or 0.0),
                        "decision_id": payload.get("decision_id"),
                        "exchange_order_id": ex_oid,
                        "created_at": now.isoformat(),
                        "expires_at": (now + timedelta(hours=settings.trading.limit_order_expiry_hours)).isoformat(),
                        "updated_at": now.isoformat(),
                    }
                )
            self._unresolved_symbols.discard(symbol.upper())
            return {
                "type": "intent_recovery_pending_limit",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 为未成交限价单，已确认/补建本地挂单记录，成交后自动补挂止损",
            }

        # Filled (fully or partially): ensure SL protection + DB position record.
        if status not in ("closed", "canceled", "cancelled", "expired"):
            final = await self._cancel_and_query(exchange, ccxt_sym, ex_oid)
            if final is None or final["filled"] < filled:
                await self.db.update_order_intent(client_order_id, "CANCEL_UNKNOWN", exchange_order_id=ex_oid)
                self.block_symbols([symbol])
                return {"type": "intent_recovery_unknown", "symbol": symbol,
                        "message": f"{symbol} 余单撤销仍未确认，继续跟踪仓位"}
            order, filled = final, float(final["filled"])
        fill_px = float(order.get("average") or order.get("price") or payload.get("entry_price") or 0.0)
        qty = filled if filled > 0 else float(payload.get("quantity") or 0.0)
        sl_px = float(payload.get("stop_loss") or 0.0)
        tp1_px = float(payload.get("tp1_price") or 0.0)
        tp2_px = float(payload.get("tp2_price") or 0.0)
        lev = float(payload.get("leverage") or 1.0)
        await self.db.update_order_intent(client_order_id, "FILLED_ATTACHING_SL", exchange_order_id=ex_oid)
        for pend in await self.db.get_pending_orders(mode):
            if str(pend.get("exchange_order_id") or "") == ex_oid:
                await self.db.update_pending_order(pend["id"], status="FILLED")

        open_rows = [r for r in await self.db.get_open_positions(mode) if r["symbol"] == symbol]
        if open_rows and str(open_rows[0].get("exchange_order_id") or "") != ex_oid:
            self.block_symbols([symbol])
            return {"type": "intent_recovery_unknown", "symbol": symbol,
                    "message": f"{symbol} 新旧订单编号不一致，禁止向新仓套用旧保护单"}
        live_map = await self._fetch_live_positions(exchange)
        if live_map is None:
            self._unresolved_symbols.add(symbol.upper())
            return {
                "type": "intent_recovery_unknown",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 已成交但拉取持仓失败，无法确认 {symbol} 是否仍持仓，已禁止新开仓等待下轮恢复",
            }
        if symbol not in live_map:
            # Filled and already closed on exchange (e.g. SL hit while down):
            # do not attach an orphan SL or create a phantom DB position.
            await self.db.update_order_intent(
                client_order_id, "FILLED_CLOSED_ON_EXCHANGE", exchange_order_id=ex_oid,
                error_msg="recovery: filled but no live position on exchange",
            )
            self._unresolved_symbols.discard(symbol.upper())
            return {
                "type": "intent_recovery_filled_closed",
                "symbol": symbol,
                "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 已成交但交易所已无 {symbol} 持仓（疑似已止损/止盈平仓），未补挂孤儿止损、未建幻影持仓记录",
            }
        close_side = "sell" if side == "LONG" else "buy"
        existing_sls: list[dict[str, Any]] = []
        try:
            open_orders = await self._fetch_all_open_orders(exchange, ccxt_sym)
            existing_sls = [o for o in open_orders if self._covers_position(o, close_side, qty, sl_px)]
        except Exception:
            self.block_symbols([symbol])
            return {"type": "intent_recovery_unknown", "symbol": symbol,
                    "message": f"{symbol} 保护单查询失败，等待恢复核对"}

        sl_id = str(existing_sls[0].get("id") or "") if existing_sls else ""
        tp_id = tp2_id = ""
        if not existing_sls:
            # Mark price for breach check; fall back to fill price.
            ref_px = fill_px
            try:
                tk = await exchange.fetch_ticker(ccxt_sym)
                ref_px = float(tk.get("last") or tk.get("mark") or fill_px)
            except Exception:
                pass
            try:
                sl_id, tp_id, tp2_id, sl_px = await self._attach_sl_tp_orders(
                    exchange, settings, ccxt_sym, side, qty, sl_px, tp1_px, tp2_px,
                    ref_price=ref_px, ref_id=client_order_id,
                )
            except Exception as sl_exc:
                closed = await self._emergency_close_position(
                    exchange, ccxt_sym, side, qty, ref=client_order_id
                )
                if closed:
                    await self.db.update_order_intent(
                        client_order_id, "SL_FAILED_EMERGENCY_CLOSED", error_msg=str(sl_exc)[:300]
                    )
                    for row in open_rows:
                        await self._settle_emergency(exchange, row, settings, mode, "启动恢复补挂止损失败，紧急平仓")
                    self._unresolved_symbols.discard(symbol.upper())
                    return {
                        "type": "intent_recovery_emergency_close",
                        "symbol": symbol,
                        "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 已成交但补挂止损失败（{sl_exc}），已紧急平仓避免裸奔",
                    }
                await self.db.update_order_intent(
                    client_order_id, "SL_FAILED_EMERGENCY_CLOSE_FAILED", error_msg=str(sl_exc)[:300]
                )
                if not open_rows:
                    await self._create_recovered_position(
                        mode, symbol, side, payload, fill_px, qty, lev, sl_px, tp1_px, tp2_px, ex_oid, "", ""
                    )
                self._unresolved_symbols.add(symbol.upper())
                return {
                    "type": "intent_recovery_emergency_close_failed",
                    "symbol": symbol,
                    "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 已成交、补挂止损失败且紧急平仓也失败，{symbol} 仓位仍裸奔，已禁止新开仓并告警，请立即人工处理",
                }

        if not open_rows:
            await self._create_recovered_position(
                mode, symbol, side, payload, fill_px, qty, lev, sl_px, tp1_px, tp2_px, ex_oid, sl_id, tp_id, tp2_id
            )
        elif sl_id and not open_rows[0].get("exchange_sl_id"):
            await self.db.update_position(open_rows[0]["id"], exchange_sl_id=sl_id)
        await self.db.update_order_intent(client_order_id, "FILLED_PROTECTED", exchange_order_id=ex_oid)
        self._unresolved_symbols.discard(symbol.upper())
        return {
            "type": "intent_recovery_protected",
            "symbol": symbol,
            "message": f"[{mode.upper()}] 启动恢复：意图 {client_order_id} 已成交，已确认硬止损 SL={sl_px:g} 并补建/确认本地持仓记录",
        }

    async def _create_recovered_position(
        self,
        mode: str,
        symbol: str,
        side: str,
        payload: dict[str, Any],
        fill_px: float,
        qty: float,
        lev: float,
        sl_px: float,
        tp1_px: float,
        tp2_px: float,
        ex_oid: str,
        sl_id: str,
        tp_id: str,
        tp2_id: str = "",
    ) -> int:
        return await self.db.create_position(
            {
                "mode": mode,
                "symbol": symbol,
                "side": side,
                "strategy": payload.get("strategy") or "RECOVERED_INTENT",
                "regime": payload.get("regime") or "UNKNOWN",
                "status": "OPEN",
                "entry_price": fill_px,
                "mark_price": fill_px,
                "peak_price": fill_px,
                "quantity": qty,
                "remaining_qty": qty,
                "notional_usdt": float(payload.get("notional_usdt") or round(qty * fill_px, 2)),
                "margin_usdt": float(payload.get("margin_usdt") or round(qty * fill_px / max(lev, 1.0), 2)),
                "leverage": lev,
                "stop_loss": sl_px,
                "initial_stop_loss": sl_px,
                "tp1_price": tp1_px,
                "tp2_price": tp2_px,
                "risk_usdt": float(payload.get("risk_usdt") or 0.0),
                "rr_ratio": float(payload.get("rr_ratio") or 0.0),
                "decision_id": payload.get("decision_id"),
                "exchange_order_id": ex_oid,
                "exchange_sl_id": sl_id,
                "exchange_tp_id": tp_id,
                "exchange_tp2_id": tp2_id,
                "opened_at": utc_now_iso(),
            }
        )
