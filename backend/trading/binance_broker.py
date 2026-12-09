"""Authenticated CCXT Binance USD-M Futures broker for Testnet and Live modes (with exchange-side hard SL/TP)."""

from __future__ import annotations

import logging
from typing import Any

import ccxt.async_support as ccxt

from backend.config import AppSettings
from backend.database import Database, utc_now_iso

logger = logging.getLogger(__name__)


class BinanceFuturesBroker:
    """Executes orders on Binance Futures Testnet or Live with isolated margin & exchange-side STOP_MARKET orders."""

    def __init__(self, database: Database) -> None:
        self.db = database

    def _create_exchange(self, settings: AppSettings, mode: str) -> ccxt.binanceusdm:
        if mode == "testnet":
            api_key = settings.trading.binance_testnet_key.strip()
            secret = settings.trading.binance_testnet_secret.strip()
        elif mode == "live":
            if not settings.trading.live_confirmed:
                raise RuntimeError("实盘模式尚未二次安全确认，禁止下单。")
            api_key = settings.trading.binance_api_key.strip()
            secret = settings.trading.binance_api_secret.strip()
        else:
            raise RuntimeError(f"Unsupported exchange broker mode: {mode}")

        if not api_key or not secret:
            raise RuntimeError(f"未配置 Binance {mode.upper()} API Key / Secret。")

        exchange = ccxt.binanceusdm(
            {
                "apiKey": api_key,
                "secret": secret,
                "enableRateLimit": True,
                "options": {"defaultType": "future", "adjustForTimeDifference": True},
            }
        )
        if mode == "testnet":
            exchange.set_sandbox_mode(True)
        return exchange

    def _to_ccxt_symbol(self, binance_sym: str) -> str:
        base = binance_sym.replace("USDT", "")
        return f"{base}/USDT:USDT"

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
            acc = await self.db.ensure_account(mode, equity or 1000.0)
            await self.db.update_account(mode, wallet_balance=round(wallet, 2))
            daily_start = float(acc.get("daily_start_equity") or equity or 1.0)
            daily_pnl = equity - daily_start
            return {
                "mode": mode,
                "wallet_balance": round(wallet, 2),
                "initial_balance": round(float(acc["initial_balance"]), 2),
                "unrealized_pnl": round(unreal, 2),
                "equity": round(equity, 2),
                "used_margin": round(used, 2),
                "available_balance": round(free, 2),
                "daily_pnl": round(daily_pnl, 2),
                "daily_pnl_pct": round(daily_pnl / daily_start * 100.0, 2) if daily_start > 0 else 0.0,
                "total_pnl": round(equity - float(acc["initial_balance"]), 2),
                "total_pnl_pct": round((equity - float(acc["initial_balance"])) / max(float(acc["initial_balance"]), 1.0) * 100.0, 2),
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
                return await self._close_symbol_on_exchange(exchange, mode, sized_order["symbol"])

            side = sized_order["side"]
            ccxt_side = "buy" if side == "LONG" else "sell"
            close_side = "sell" if side == "LONG" else "buy"
            lev = int(max(1, round(sized_order["leverage"])))

            # Ensure isolated margin + target leverage
            try:
                await exchange.set_margin_mode("isolated", ccxt_sym)
            except Exception:
                pass
            try:
                await exchange.set_leverage(lev, ccxt_sym)
            except Exception as exc:
                logger.warning("set_leverage warning for %s: %s", ccxt_sym, exc)

            qty = float(exchange.amount_to_precision(ccxt_sym, sized_order["quantity"]))
            sl_px = float(exchange.price_to_precision(ccxt_sym, sized_order["stop_loss"]))
            tp1_px = float(exchange.price_to_precision(ccxt_sym, sized_order["tp1_price"]))
            tp2_px = float(exchange.price_to_precision(ccxt_sym, sized_order["tp2_price"]))

            if sized_order["order_type"] == "MARKET":
                main_order = await exchange.create_order(ccxt_sym, "market", ccxt_side, qty)
                fill_px = float(main_order.get("average") or main_order.get("price") or sized_order["entry_price"])
            else:
                limit_px = float(exchange.price_to_precision(ccxt_sym, sized_order["entry_price"]))
                main_order = await exchange.create_order(ccxt_sym, "limit", ccxt_side, qty, limit_px)
                fill_px = limit_px

            # Immediately place exchange-side hard STOP_MARKET (reduceOnly) so crash/network outage stays protected
            sl_order = await exchange.create_order(
                ccxt_sym,
                "STOP_MARKET",
                close_side,
                qty,
                None,
                params={"stopPrice": sl_px, "reduceOnly": True, "workingType": "MARK_PRICE"},
            )
            tp_qty = float(exchange.amount_to_precision(ccxt_sym, qty * settings.risk.tp1_close_ratio))
            tp_order = await exchange.create_order(
                ccxt_sym,
                "TAKE_PROFIT_MARKET",
                close_side,
                tp_qty,
                None,
                params={"stopPrice": tp1_px, "reduceOnly": True, "workingType": "MARK_PRICE"},
            )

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
                    "quantity": qty,
                    "remaining_qty": qty,
                    "notional_usdt": sized_order["notional_usdt"],
                    "margin_usdt": sized_order["margin_usdt"],
                    "leverage": lev,
                    "stop_loss": sl_px,
                    "initial_stop_loss": sl_px,
                    "tp1_price": tp1_px,
                    "tp2_price": tp2_px,
                    "risk_usdt": sized_order["risk_usdt"],
                    "rr_ratio": sized_order["rr_ratio"],
                    "decision_id": decision_id,
                    "exchange_order_id": str(main_order.get("id", "")),
                    "exchange_sl_id": str(sl_order.get("id", "")),
                    "exchange_tp_id": str(tp_order.get("id", "")),
                    "opened_at": utc_now_iso(),
                }
            )
            return {
                "status": "submitted",
                "position_id": pos_id,
                "exchange_order_id": str(main_order.get("id", "")),
                "summary": f"[{mode.upper()}] 已下单 {sized_order['symbol']} {side} {lev}x qty={qty}，交易所端硬止损 SL={sl_px} 已挂好",
            }
        finally:
            await exchange.close()

    async def _close_symbol_on_exchange(self, exchange: ccxt.binanceusdm, mode: str, binance_sym: str) -> dict[str, Any]:
        ccxt_sym = self._to_ccxt_symbol(binance_sym)
        await exchange.cancel_all_orders(ccxt_sym)
        positions = await exchange.fetch_positions([ccxt_sym])
        closed_any = False
        for p in positions:
            contracts = abs(float(p.get("contracts") or 0.0))
            if contracts > 0:
                close_side = "sell" if p.get("side") == "long" else "buy"
                await exchange.create_order(ccxt_sym, "market", close_side, contracts, params={"reduceOnly": True})
                closed_any = True
        for row in await self.db.get_open_positions(mode):
            if row["symbol"] == binance_sym:
                await self.db.update_position(row["id"], status="CLOSED", close_reason="交易所平仓", closed_at=utc_now_iso())
        return {"status": "closed" if closed_any else "ignored", "summary": f"[{mode.upper()}] 已市价平仓并撤销 {binance_sym} 全部挂单"}

    async def emergency_close_all(self, settings: AppSettings, mode: str) -> list[dict[str, Any]]:
        exchange = self._create_exchange(settings, mode)
        results: list[dict[str, Any]] = []
        try:
            positions = await exchange.fetch_positions()
            for p in positions:
                contracts = abs(float(p.get("contracts") or 0.0))
                if contracts > 0:
                    sym = p["symbol"]
                    close_side = "sell" if p.get("side") == "long" else "buy"
                    await exchange.cancel_all_orders(sym)
                    await exchange.create_order(sym, "market", close_side, contracts, params={"reduceOnly": True})
                    results.append({"symbol": sym, "closed_qty": contracts})
            for row in await self.db.get_open_positions(mode):
                await self.db.update_position(row["id"], status="CLOSED", close_reason="紧急全平", closed_at=utc_now_iso())
            return results
        finally:
            await exchange.close()
