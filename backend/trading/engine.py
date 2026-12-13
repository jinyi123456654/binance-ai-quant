"""Master trading engine orchestrating scheduled radar scans, AI committee sessions, ticks, and stats."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from datetime import datetime, timezone
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend.agents.committee import TradingCommittee
from backend.agents.llm_client import LLMCallError
from backend.agents.position_guard import PositionGuardian
from backend.agents.review_coach import PostTradeCoach
from backend.config import ConfigManager, config_manager
from backend.database import Database, db
from backend.live_state import live_hub
from backend.market.binance_data import BinanceMarketClient, market_client, worst_data_source
from backend.market.indicator_strategies import (
    detect_indicator_signals,
    evaluate_binance_coin_intelligence,
    summarize_symbol_confluence,
)
from backend.market.indicators import compute_atr
from backend.market.news_macro import NewsMacroService, news_macro_service
from backend.market.screener import Top30Screener
from backend.notify.notifier import Notifier, notifier
from backend.trading.binance_broker import BinanceFuturesBroker
from backend.trading.paper_broker import PaperBroker
from backend.trading.risk_engine import RiskEngine, risk_engine

logger = logging.getLogger(__name__)


class TradingEngine:
    """Coordinates Top-N screening, 5-agent AI committee, precision indicator engine, deterministic risk checks, brokers, and scheduler."""

    def __init__(
        self,
        cfg_mgr: ConfigManager = config_manager,
        database: Database = db,
        market: BinanceMarketClient = market_client,
        news_svc: NewsMacroService = news_macro_service,
        risk: RiskEngine = risk_engine,
        notify_svc: Notifier = notifier,
    ) -> None:
        self.cfg_mgr = cfg_mgr
        self.db = database
        self.market = market
        self.news_svc = news_svc
        self.risk = risk
        self.notify = notify_svc
        self.screener = Top30Screener(market)
        self.committee = TradingCommittee(market, news_svc)
        self.position_guard = PositionGuardian(market)
        self.review_coach = PostTradeCoach(market)
        self.paper_broker = PaperBroker(database)
        self.binance_broker = BinanceFuturesBroker(database)
        self.scheduler = AsyncIOScheduler(timezone="UTC")
        self._committee_lock = asyncio.Lock()
        self._guard_lock = asyncio.Lock()
        self._indicator_lock = asyncio.Lock()
        self._order_exec_lock = asyncio.Lock()
        self.binance_broker.entry_allowed = self._entry_allowed
        self._watch_task: asyncio.Task | None = None
        self._sync_pending = asyncio.Event()
        self._sync_worker: asyncio.Task | None = None
        self.last_sync_at: str | None = None
        self.sync_error = False
        self.stream_state = "idle"
        self._last_committee_ts: float = 0.0
        self._last_guard_ai_ts: float = 0.0
        self._last_indicator_ai_ts: float = 0.0
        self._last_reverse_ts: dict[str, float] = {}
        self._last_tighten_ts: dict[str, float] = {}
        self._last_anomaly_sig_ts: dict[str, float] = {}
        self._daily_tokens_date: str = ""
        self._daily_tokens_used: int = 0
        self._last_indicator_reject: dict[tuple[str, str, str], float] = {}
        self._last_snapshot_ts: float = 0.0
        self._funding_rate_cache: dict[str, float] = {}
        self._funding_rate_cache_ts: float = 0.0
        self._last_decay_alert_ts: dict[str, float] = {}
        self._daily_closes_cache: dict[tuple[str, str], list[float]] = {}
        self._started = False

    def _entry_allowed(self, snapshot: Any) -> bool:
        # ConfigManager replaces the whole object on every update. A pause followed
        # by a resume must never revive a decision from before the pause.
        return snapshot is self.cfg_mgr.settings and not snapshot.trading.paused

    async def _entry_quote(self, settings: Any, symbol: str, action: str, reference: float) -> float:
        if settings.trading.mode == "paper":
            return reference
        return await self.market.entry_price(symbol, action)

    async def _watch_orders(self) -> None:
        """Wake the serialized REST reconciler immediately on private fill events."""
        while True:
            snapshot = self.cfg_mgr.settings
            mode = snapshot.trading.mode
            if mode == "paper":
                self.stream_state = "idle"
                await asyncio.sleep(2)
                continue
            exchange = None
            try:
                exchange = self.binance_broker._create_exchange(snapshot, mode, streaming=True)
                self.stream_state = "connecting"
                while snapshot is self.cfg_mgr.settings:
                    pending = asyncio.create_task(exchange.watch_orders())
                    try:
                        while not pending.done() and snapshot is self.cfg_mgr.settings:
                            await asyncio.wait([pending], timeout=2)
                        if snapshot is not self.cfg_mgr.settings:
                            break
                        orders = pending.result()
                        self.stream_state = "receiving"
                        if any(o.get("filled") or o.get("status") in ("closed", "canceled", "expired")
                               for o in orders):
                            self._sync_pending.set()
                    finally:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
            except Exception as exc:
                self.stream_state = "polling"
                logger.warning("Order stream unavailable (%s), REST polling remains active", type(exc).__name__)
                await asyncio.sleep(10)
            finally:
                if exchange is not None:
                    try:
                        await exchange.close()
                    except Exception:
                        logger.warning("Order stream cleanup failed")

    async def _consume_fills(self) -> None:
        while True:
            await self._sync_pending.wait()
            self._sync_pending.clear()
            try:
                if self.cfg_mgr.settings.trading.mode != "paper":
                    await self.tick_positions()
            except Exception:
                self.sync_error = True
                logger.exception("Fill reconciliation failed")

    async def _get_daily_closes(self, symbol: str) -> list[float]:
        """Completed UTC daily closes (400 bars) for the vol exposure filter.

        Cached per (symbol, UTC date). Any failure returns [] so the risk
        engine fail-safe applies (no exposure reduction, logged there).
        """
        if not symbol:
            return []
        key = (symbol, datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        cached = self._daily_closes_cache.get(key)
        if cached is not None:
            return cached
        closes: list[float] = []
        try:
            df = await self.market.get_klines(symbol, "1d", 400)
            if df is not None and not df.empty and "Close" in df.columns:
                closes = [float(c) for c in df["Close"].tolist() if float(c) > 0]
        except Exception as exc:
            logger.warning("日线拉取失败 %s（波动率过滤器将 fail-safe）: %s", symbol, exc)
            closes = []
        # Keep cache bounded: only today's entries matter.
        self._daily_closes_cache = {k: v for k, v in self._daily_closes_cache.items() if k[1] == key[1]}
        self._daily_closes_cache[key] = closes
        return closes

    async def start(self) -> None:
        if self._started:
            return
        await self.db.init()
        settings = self.cfg_mgr.settings
        await self.db.ensure_account("paper", settings.trading.initial_paper_balance)
        curve = await self.db.get_equity_curve("paper", limit=1)
        if not curve:
            await self.db.add_equity_snapshot(
                "paper",
                settings.trading.initial_paper_balance,
                0.0,
                settings.trading.initial_paper_balance,
                0,
            )

        self.scheduler.add_job(self.tick_positions, "interval", seconds=20, id="tick_positions", max_instances=1)
        self.scheduler.add_job(
            self.scheduled_position_guard_job,
            "interval",
            minutes=1,
            id="position_guard",
            max_instances=1,
        )
        self.scheduler.add_job(
            self.scheduled_indicator_job,
            "interval",
            minutes=settings.trading.indicator_scan_interval_minutes,
            id="indicator_scan",
            max_instances=1,
        )
        self.scheduler.add_job(
            self.scheduled_radar_job,
            "interval",
            minutes=settings.trading.radar_interval_minutes,
            id="radar_scan",
            max_instances=1,
        )
        self.scheduler.add_job(
            self.scheduled_committee_job,
            "interval",
            minutes=settings.trading.committee_interval_minutes,
            id="committee_cycle",
            max_instances=1,
        )
        self.scheduler.add_job(self.daily_summary_job, "cron", hour=0, minute=5, id="daily_summary")
        await self._startup_recovery()
        if settings.trading.mode != "paper" or self.review_coach.has_any_llm_key(settings):
            try:
                await self.committee.client.ensure_models_validated(settings.llm)
            except Exception as exc:
                logger.error("LLM model validation failed at startup: %s", exc)
                await self.db.log_event("CRITICAL", "LLM", f"模型校验失败，LLM 调用将 fail-closed: {exc}")
        self._sync_pending = asyncio.Event()
        self._watch_task = asyncio.create_task(self._watch_orders())
        self._sync_worker = asyncio.create_task(self._consume_fills())
        self.scheduler.start()
        self._started = True
        self.sync_agent_models()
        self._refresh_schedule_times()
        self.cleanup_old_charts()
        live_hub.emit("risk_executor", f"引擎启动完成（{settings.trading.mode.upper()}），进入 24/7 AI+指标双引擎巡航守护")
        await self.db.log_event("INFO", "SYSTEM", "量化引擎启动完成，进入 24/7 AI 投委会 + 经典指标双引擎自动监控状态")

    async def _startup_recovery(self) -> list[dict[str, Any]]:
        """Reconcile pending order intents against the exchange before any new
        entry is allowed (P0-1). Unknown intents block their symbol; recovery
        failure blocks every symbol that still has a non-terminal intent."""
        settings = self.cfg_mgr.settings
        mode = settings.trading.mode
        if mode == "paper":
            return []
        try:
            async with self._order_exec_lock:
                events = await self.binance_broker.recover_pending_intents(settings, mode)
        except Exception as exc:
            logger.error("Startup intent recovery failed (%s): %s", mode, exc)
            try:
                pending = await self.db.get_order_intents(
                    mode,
                    limit=-1,
                    statuses=self.binance_broker.RECOVERABLE_INTENT_STATUSES,
                )
                self.binance_broker.block_symbols([i["symbol"] for i in pending])
            except Exception as db_exc:
                logger.error("Failed to load pending intents after recovery failure: %s", db_exc)
            await self.db.log_event(
                "CRITICAL",
                "EXECUTION",
                f"启动恢复对账失败（{exc}），存在未决意图的币种已禁止新开仓，请人工核查币安持仓/挂单",
            )
            if settings.notify.notify_on_risk_halt:
                await self.notify.send_alert(
                    settings.notify,
                    "启动恢复对账失败",
                    [f"模式: `{mode.upper()}`", f"错误: {exc}", "未决意图币种已禁止新开仓，请立即人工核查。"],
                    color="red",
                )
            return []
        critical_types = {
            "intent_recovery_unknown",
            "intent_recovery_emergency_close_failed",
            "intent_recovery_emergency_close",
        }
        for ev in events:
            level = "CRITICAL" if ev.get("type") in critical_types else "INFO"
            live_hub.emit("risk_executor", ev["message"], level="ERROR" if level == "CRITICAL" else "INFO")
            await self.db.log_event(level, "EXECUTION", ev["message"], ev)
            if ev.get("type") in critical_types and settings.notify.notify_on_risk_halt:
                await self.notify.send_alert(
                    settings.notify, f"启动恢复告警 | {ev.get('symbol', '')}", [ev["message"]], color="red"
                )
        return events

    async def cancel_pending_order_locked(self, order: dict[str, Any]) -> dict[str, Any]:
        """Cancel a pending limit order inside the order execution lock.
        NOTE: backend/app.py should call this instead of the broker directly."""
        settings = self.cfg_mgr.settings
        async with self._order_exec_lock:
            return await self.binance_broker.cancel_pending_order(settings, order["mode"], order)

    async def cleanup_orphan_orders_locked(self) -> dict[str, Any]:
        """Orphan-order cleanup inside the order execution lock.
        NOTE: backend/app.py should call this instead of the broker directly."""
        settings = self.cfg_mgr.settings
        mode = settings.trading.mode
        async with self._order_exec_lock:
            return await self.binance_broker.cleanup_orphan_orders(settings, mode)

    def reschedule_jobs(self) -> None:
        """Hot-reload APScheduler radar/committee/indicator intervals immediately when changed via Web UI."""
        if not self._started:
            return
        settings = self.cfg_mgr.settings
        try:
            self.scheduler.reschedule_job(
                "indicator_scan", trigger="interval", minutes=settings.trading.indicator_scan_interval_minutes
            )
            self.scheduler.reschedule_job(
                "radar_scan", trigger="interval", minutes=settings.trading.radar_interval_minutes
            )
            self.scheduler.reschedule_job(
                "committee_cycle", trigger="interval", minutes=settings.trading.committee_interval_minutes
            )
        except Exception as exc:
            logger.warning("Scheduler hot-reschedule warning: %s", exc)
        self._refresh_schedule_times()

    def cleanup_old_charts(self, keep_latest: int = 200) -> int:
        """Prune old K-line chart PNGs beyond keep_latest so 24/7 cloud disks never fill up."""
        from backend.config import CHARTS_DIR

        try:
            pngs = sorted(CHARTS_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
            removed = 0
            for old_f in pngs[keep_latest:]:
                try:
                    old_f.unlink()
                    removed += 1
                except Exception:
                    pass
            return removed
        except Exception:
            return 0

    def sync_agent_models(self) -> None:
        routes = self.cfg_mgr.settings.llm.routes
        top_n = self.cfg_mgr.settings.trading.top_n_market_cap
        if "radar" in live_hub.nodes:
            live_hub.nodes["radar"]["model"] = f"Top-{top_n} Quant"
        for key, route in routes.items():
            if key in live_hub.nodes:
                live_hub.nodes[key]["model"] = f"{route.provider}/{route.model}"
        live_hub._schedule_broadcast()

    def _refresh_schedule_times(self) -> None:
        if not self._started:
            return
        r_job = self.scheduler.get_job("radar_scan")
        c_job = self.scheduler.get_job("committee_cycle")
        r_next = r_job.next_run_time.isoformat() if r_job and r_job.next_run_time else None
        c_next = c_job.next_run_time.isoformat() if c_job and c_job.next_run_time else None
        live_hub.set_schedule_times(r_next, c_next)

    async def stop(self) -> None:
        if self._started:
            self.scheduler.shutdown(wait=False)
            self._started = False
        tasks = [t for t in (self._watch_task, self._sync_worker) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._watch_task = self._sync_worker = None
        await self.market.close()
        await self.news_svc.close()
        await self.notify.close()

    async def get_account_summary(self) -> dict[str, Any]:
        settings = self.cfg_mgr.settings
        mode = settings.trading.mode
        if mode == "paper":
            return await self.paper_broker.get_account_summary(settings)
        try:
            return await self.binance_broker.get_account_summary(settings, mode)
        except Exception as exc:
            logger.warning("Exchange account fetch failed (%s): %s", mode, exc)
            return {
                "mode": mode,
                "wallet_balance": 0.0,
                "initial_balance": 0.0,
                "unrealized_pnl": 0.0,
                "equity": 0.0,
                "used_margin": 0.0,
                "available_balance": 0.0,
                "daily_pnl": 0.0,
                "daily_pnl_pct": 0.0,
                "total_pnl": 0.0,
                "total_pnl_pct": 0.0,
                "consecutive_losses": 0,
                "cooldown_until": None,
                "halted_reason": None,
                "daily_start_equity": 0.0,
                "exchange_error": str(exc),
            }

    async def _get_tp1_atr15_map(self, open_pos: list[dict[str, Any]]) -> dict[str, float]:
        """Fetch 15m ATR for open positions that already hit TP1 (throttled every 60s)."""
        tp1_syms = list({p["symbol"] for p in open_pos if p.get("tp1_hit")})
        if not tp1_syms:
            return {}
        now_ts = time.time()
        cache = getattr(self, "_atr15_cache", {})
        cache_ts = getattr(self, "_atr15_cache_ts", 0.0)
        if (now_ts - cache_ts) < 60 and all(s in cache for s in tp1_syms):
            return cache
        from backend.market.indicators import summarize_timeframe

        out: dict[str, float] = {}
        for sym in tp1_syms:
            try:
                df15 = await self.market.get_klines(sym, "15m", 30)
                out[sym] = float(summarize_timeframe(df15, "15m").get("atr14") or 0.0)
            except Exception:
                out[sym] = 0.0
        self._atr15_cache = out
        self._atr15_cache_ts = now_ts
        return out

    async def _get_open_funding_rates(self, open_pos: list[dict[str, Any]]) -> dict[str, float]:
        """Fetch live funding rates (decimal fraction) for open symbols, throttled every 10 minutes."""
        open_syms = list({p["symbol"] for p in open_pos if p.get("symbol")})
        if not open_syms:
            return {}
        now_ts = time.time()
        if (now_ts - self._funding_rate_cache_ts) < 600 and all(s in self._funding_rate_cache for s in open_syms):
            return {s: self._funding_rate_cache[s] for s in open_syms}

        async def _fetch_fr(sym: str) -> tuple[str, float | None]:
            try:
                deriv = await self.market.get_derivatives_metrics(sym)
                fr = deriv.get("funding_rate")
                if fr is None and deriv.get("funding_rate_pct") is not None:
                    fr = float(deriv["funding_rate_pct"]) / 100.0
                return sym, (float(fr) if fr is not None else None)
            except Exception:
                return sym, None

        updated = dict(self._funding_rate_cache)
        for sym, fr_val in await asyncio.gather(*(_fetch_fr(s) for s in open_syms)):
            if fr_val is not None:
                updated[sym] = fr_val
        self._funding_rate_cache = updated
        self._funding_rate_cache_ts = now_ts
        return {s: updated[s] for s in open_syms if s in updated}

    async def _compute_btc_guard_context(self) -> dict[str, Any]:
        """Evaluate BTC 15m + 1H resonant extreme shock and 1H strong bear impulse (never blocks normal chop)."""
        from backend.market.indicators import summarize_timeframe

        try:
            df15, df1h = await asyncio.gather(
                self.market.get_klines("BTCUSDT", "15m", 60),
                self.market.get_klines("BTCUSDT", "1h", 60),
            )
            if {df15.attrs.get("data_source"), df1h.attrs.get("data_source")} == {"synthetic_demo"}:
                return {
                    "bear_shock": False,
                    "bull_shock": False,
                    "strong_bear_impulse": False,
                    "btc_regime_1h": "RANGING",
                    "summary": "离线合成行情跳过 BTC 极端趋势闸门，允许测试与演练",
                }
            s15 = summarize_timeframe(df15, "15m")
            s1h = summarize_timeframe(df1h, "1h")
            c15_now = float(df15["Close"].iloc[-1])
            c15_prev = float(df15["Close"].iloc[-3]) if len(df15) >= 3 else c15_now
            chg_15m = round((c15_now - c15_prev) / max(c15_prev, 1e-9) * 100.0, 2)
            c1h_now = float(df1h["Close"].iloc[-1])
            c1h_prev = float(df1h["Close"].iloc[-2]) if len(df1h) >= 2 else c1h_now
            chg_1h = round((c1h_now - c1h_prev) / max(c1h_prev, 1e-9) * 100.0, 2)

            below_both = s15["price"] < s15["ema20"] and s1h["price"] < s1h["ema20"]
            above_both = s15["price"] > s15["ema20"] and s1h["price"] > s1h["ema20"]
            bear_shock = below_both and (chg_1h <= -1.2 or chg_15m <= -0.8)
            bull_shock = above_both and (chg_1h >= 1.2 or chg_15m >= 0.8)

            vol_1h = float(s1h.get("vol_ratio") or 1.0)
            taker_1h = float(s1h.get("taker_buy_pct") or 50.0)
            cvd_1h = s1h.get("cvd_48")
            cvd_div_1h = str(s1h.get("cvd_div") or "NONE").upper()
            neg_flow = (
                (taker_1h <= 46.5)
                or (cvd_1h is not None and float(cvd_1h) < 0.0 and taker_1h <= 50.0)
                or (cvd_div_1h == "BEAR")
            )
            strong_bear_impulse = (
                s1h["price"] < s1h["ema20"]
                and chg_1h <= -0.6
                and vol_1h >= 1.35
                and neg_flow
            )

            if bear_shock:
                summary = f"BTC 15m({chg_15m:+.2f}%)/1H({chg_1h:+.2f}%) 共振跌破均线急跌"
            elif strong_bear_impulse:
                summary = (
                    f"BTC 1H 放量({vol_1h:.1f}x)跌破 EMA20 且负向资金流"
                    f"(买盘{taker_1h:.0f}% / {chg_1h:+.2f}%)，限制山寨净多仓<=1"
                )
            elif bull_shock:
                summary = f"BTC 15m({chg_15m:+.2f}%)/1H({chg_1h:+.2f}%) 共振突破均线急拉"
            else:
                summary = f"BTC 15m({chg_15m:+.2f}%)/1H({chg_1h:+.2f}%) 正常波动，允许山寨开仓"
            return {
                "bear_shock": bear_shock,
                "bull_shock": bull_shock,
                "strong_bear_impulse": strong_bear_impulse,
                "btc_regime_1h": s1h.get("regime", "RANGING"),
                "chg_15m_pct": chg_15m,
                "chg_1h_pct": chg_1h,
                "summary": summary,
            }
        except Exception:
            return {
                "bear_shock": False,
                "bull_shock": False,
                "strong_bear_impulse": False,
                "btc_regime_1h": "RANGING",
                "summary": "BTC 趋势数据跳过，允许交易",
            }

    async def tick_positions(self) -> list[dict[str, Any]]:
        """Update mark prices and enforce SL / TP1(+breakeven) / Post-TP1 Trailing Stop / TP2 / limit fills."""
        settings = self.cfg_mgr.settings
        mode = settings.trading.mode
        events: list[dict[str, Any]] = []

        async with self._order_exec_lock:
            settings = self.cfg_mgr.settings
            mode = settings.trading.mode
            if mode == "paper":
                open_pos = await self.db.get_open_positions("paper")
                pending = await self.db.get_pending_orders("paper")
                symbols = list({p["symbol"] for p in open_pos} | {o["symbol"] for o in pending})
                if symbols:
                    prices = await self.market.get_mark_prices(symbols)
                    atr15_map = await self._get_tp1_atr15_map(open_pos) if settings.risk.trailing_stop_after_tp1 else {}
                    funding_rates = await self._get_open_funding_rates(open_pos)
                    events = await self.paper_broker.process_market_ticks(
                        settings,
                        prices,
                        funding_rates=funding_rates or None,
                        atr_15m_map=atr15_map,
                    )
            else:
                try:
                    if getattr(self.binance_broker, "_unresolved_symbols", None):
                        events.extend(
                            await self.binance_broker.recover_pending_intents(settings, mode)
                        )
                    open_pos = await self.db.get_open_positions(mode)
                    atr15_map = await self._get_tp1_atr15_map(open_pos) if settings.risk.trailing_stop_after_tp1 else {}
                    events.extend(
                        await self.binance_broker.sync_exchange_state(settings, mode, atr_15m_map=atr15_map)
                    )
                    self.sync_error = any(ev["type"] in ("position_fetch_failed", "sl_watchdog_error")
                                          or ev["type"].endswith("_failed") for ev in events)
                    if not self.sync_error:
                        self.last_sync_at = datetime.now(timezone.utc).isoformat()
                except Exception as exc:
                    self.sync_error = True
                    logger.exception("Exchange state sync error (%s)", mode)
                    await self.db.log_event("ERROR", "EXECUTION", f"持仓对账异常 {type(exc).__name__}，等待重试")

        for ev in events:
            live_hub.emit("risk_executor", ev["message"], level="INFO")
            await self.db.log_event("INFO", "EXECUTION", ev["message"], ev)
            if ev.get("type") == "position_closed":
                pid = ev.get("position_id") or ev.get("detail", {}).get("position_id")
                lid = ev.get("lesson_id") or ev.get("detail", {}).get("lesson_id")
                if pid:
                    self.schedule_post_trade_review(int(pid), int(lid) if lid else None)
            if settings.notify.notify_on_trade:
                color = "green" if "TP" in ev["message"] or "+" in ev["message"] else "orange"
                await self.notify.send_alert(settings.notify, f"交易动态 | {ev['symbol']}", [ev["message"]], color=color)
            if ev.get("detail", {}).get("halted_reason") and settings.notify.notify_on_risk_halt:
                await self.notify.send_alert(
                    settings.notify,
                    "风控熔断警报",
                    [ev["detail"]["halted_reason"], "系统已自动停止开新仓，请前往网页后台排查。"],
                    color="red",
                )

        # Record equity curve snapshot every 5 minutes
        now_ts = time.time()
        if (now_ts - self._last_snapshot_ts) >= 300:
            summary = await self.get_account_summary()
            if not summary.get("exchange_error") and summary["equity"] > 0:
                await self.db.add_equity_snapshot(
                    mode,
                    summary["wallet_balance"],
                    summary["unrealized_pnl"],
                    summary["equity"],
                    len(await self.db.get_open_positions(mode)),
                )
            self._last_snapshot_ts = now_ts

        self._refresh_schedule_times()
        return events

    def schedule_post_trade_review(self, position_id: int, lesson_id: int | None = None) -> None:
        """Fire-and-forget async deep post-trade AI review so closing an order is never delayed."""
        if not self.review_coach.has_any_llm_key(self.cfg_mgr.settings):
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.run_post_trade_review(position_id, lesson_id))
        except RuntimeError:
            pass

    async def run_post_trade_review(self, position_id: int, lesson_id: int | None = None) -> dict[str, Any] | None:
        """Run AI Post-Trade Deep Review Coach and upgrade the stored trade_lesson with actionable rules."""
        settings = self.cfg_mgr.settings
        if not self.review_coach.has_any_llm_key(settings):
            return None
        pos = await self.db.get_position(position_id)
        if not pos:
            return None
        orig_session = None
        if pos.get("decision_id"):
            orig_session = await self.db.get_committee_session(int(pos["decision_id"]))
        if lesson_id is None:
            existing = await self.db.get_lesson_by_position(position_id)
            if existing:
                lesson_id = int(existing["id"])
        try:
            live_hub.emit("chief_trader", f"AI 战后复盘教练正在深度复盘 {pos['symbol']} 已平仓交易...", level="INFO")
            review = await self.review_coach.review_closed_position(settings, pos, original_session=orig_session)
            if lesson_id and not review.get("skip_lesson_update"):
                await self.db.update_lesson(lesson_id, review["summary"])
            live_hub.emit("chief_trader", f"战后深度复盘已写入大总管错题本：{review['summary'][:110]}", level="INFO")
            await self.db.log_event("INFO", "COACH", review["summary"], review.get("data"))
            if settings.notify.notify_on_trade:
                await self.notify.send_alert(
                    settings.notify,
                    f"AI 战后深度复盘 | {pos['symbol']}",
                    [review["summary"]],
                    color="blue",
                )
            return review
        except Exception as exc:
            logger.warning("Post-trade review coach failed for position #%s: %s", position_id, exc)
            return None

    async def run_radar_scan(self) -> dict[str, Any]:
        settings = self.cfg_mgr.settings
        top_n = settings.trading.top_n_market_cap
        t0 = time.perf_counter()
        live_hub.set_phase("SCANNING")
        live_hub.set_node(
            "radar",
            "working",
            f"正在并发扫描市值前 {top_n} 非稳定币 K 线、量能与支撑压力位...",
            model=f"Top-{top_n} Quant",
            log_level="INFO",
        )
        try:
            news = await self.news_svc.fetch_news(cryptopanic_key=settings.trading.cryptopanic_api_key)
            scan = await self.screener.run_radar_scan(
                top_n=top_n,
                top_k=settings.trading.radar_top_k,
                blacklist=settings.trading.symbol_blacklist,
                news_mentions=news.get("mentions", {}),
            )
            await self.db.save_radar_scan(
                universe_size=scan["universe_size"],
                btc_price=scan["btc_price"],
                btc_change_24h=scan["btc_change_24h"],
                top_candidates=scan["top_candidates"],
                all_scores=scan["all_scores"],
                data_source=scan.get("data_source", "unavailable"),
            )
            top_str = " · ".join(
                f"{c['base']}({c['score']})" for c in scan["top_candidates"][:4]
            )
            live_hub.set_node(
                "radar",
                "done",
                f"已扫完 {scan['universe_size']} 币种（BTC {scan['btc_price']:,.2f}）",
                detail=f"锁定高分候选: {top_str}",
                model=f"{scan.get('data_source', 'binance')}",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                log_level="INFO",
            )
            if live_hub.phase == "SCANNING":
                live_hub.set_phase("MONITORING")
            self._refresh_schedule_times()
            return scan
        except Exception as exc:
            live_hub.set_node("radar", "error", f"雷达扫描失败: {str(exc)[:90]}", log_level="ERROR")
            live_hub.set_phase("MONITORING")
            raise

    async def scheduled_radar_job(self) -> None:
        try:
            scan = await self.run_radar_scan()
            settings = self.cfg_mgr.settings
            if settings.trading.paused or not settings.trading.enable_alert_wakeup:
                return
            top_score = scan["top_candidates"][0]["score"] if scan["top_candidates"] else 0.0
            # Alert wakeup if score exceeds threshold and at least 20 min passed since last committee
            if top_score >= settings.trading.wakeup_score_threshold and (time.time() - self._last_committee_ts) > 1200:
                await self.db.log_event(
                    "INFO",
                    "WAKEUP",
                    f"雷达捕捉高分异动 ({scan['top_candidates'][0]['symbol']} 评分 {top_score})，提前唤醒 AI 投委会",
                )
                await self.run_committee_cycle(trigger_type="alert_wakeup", precomputed_scan=scan)
        except Exception as exc:
            logger.exception("Scheduled radar job error: %s", exc)
            await self.db.log_event("ERROR", "RADAR", f"雷达扫描异常: {exc}")

    async def scheduled_committee_job(self) -> None:
        settings = self.cfg_mgr.settings
        if settings.trading.paused:
            return
        if self._indicator_lock.locked() or self._committee_lock.locked():
            return
        try:
            await self.run_committee_cycle(trigger_type="scheduled_1h")
        except Exception as exc:
            logger.exception("Scheduled committee job error: %s", exc)
            await self.db.log_event("ERROR", "COMMITTEE", f"AI 投委会定时巡检异常: {exc}")

    async def scheduled_indicator_job(self) -> None:
        settings = self.cfg_mgr.settings
        if settings.trading.paused or not settings.trading.indicator_engine_enabled:
            return
        if self._committee_lock.locked() or self._indicator_lock.locked():
            return
        try:
            await self.run_indicator_strategy_scan(force=False)
        except Exception as exc:
            logger.warning("Scheduled indicator strategy scan warning: %s", exc)

    async def get_strategy_decay_status(
        self,
        mode: str | None = None,
        window: int = 20,
        min_trades: int = 15,
        min_pf: float = 0.85,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate rolling OOS Profit Factor per strategy; flags strategies with >=15 trades and PF < 0.85."""
        target_mode = mode or self.cfg_mgr.settings.trading.mode
        closed = await self.db.get_closed_positions(target_mode, limit=500)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for pos in closed:
            strat = str(pos.get("strategy") or "").strip()
            if not strat:
                continue
            bucket = grouped.setdefault(strat, [])
            if len(bucket) < window:
                bucket.append(pos)

        status: dict[str, dict[str, Any]] = {}
        for strat, trades in grouped.items():
            n = len(trades)
            pnls = [float(p.get("realized_pnl") or 0.0) - float(p.get("funding_paid") or 0.0) for p in trades]
            gross_profit = sum(x for x in pnls if x > 0.0)
            gross_loss = abs(sum(x for x in pnls if x < 0.0))
            wins = sum(1 for x in pnls if x > 0.0)
            if gross_loss > 1e-9:
                pf = round(gross_profit / gross_loss, 3)
            elif gross_profit > 0.0:
                pf = 99.0
            else:
                pf = 1.0
            degraded = n >= min_trades and pf < min_pf
            status[strat] = {
                "strategy": strat,
                "trades": n,
                "wins": wins,
                "win_rate": round(wins / n * 100.0, 1) if n > 0 else 0.0,
                "gross_profit": round(gross_profit, 2),
                "gross_loss": round(gross_loss, 2),
                "profit_factor": pf,
                "degraded": degraded,
                "action": "ai_review" if degraded else "normal",
            }
        return status

    async def run_indicator_strategy_scan(
        self,
        force: bool = False,
        precomputed_scan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dual-Engine Precision Indicator Scanner: 8 Regime-Gated Strategies (15m/1H/4H) + Binance derivatives."""
        async with self._indicator_lock:
            settings = self.cfg_mgr.settings
            if not force and (settings.trading.paused or not settings.trading.indicator_engine_enabled):
                return {"status": "disabled", "scanned": 0, "signals_found": [], "executed": None, "summary": "经典指标直驱引擎已关闭或系统已暂停"}

            enabled_flags = {
                "boll_reversion": settings.trading.strat_boll_reversion,
                "macd_zero_cross": settings.trading.strat_macd_zero_cross,
                "macd_zero_breakout": settings.trading.strat_macd_zero_breakout,
                "rsi_wick_reversal": settings.trading.strat_rsi_wick_reversal,
                "supertrend_kdj": settings.trading.strat_supertrend_kdj,
                "squeeze_breakout": settings.trading.strat_squeeze_breakout,
                "holy_grail_pullback": settings.trading.strat_holy_grail_pullback,
                "sfp_sweep": settings.trading.strat_sfp_sweep,
                "regime_filter_enabled": settings.trading.regime_filter_enabled,
            }
            if not any(v for k, v in enabled_flags.items() if k != "regime_filter_enabled"):
                return {"status": "no_strategies_enabled", "scanned": 0, "signals_found": [], "executed": None, "summary": "请在设置中至少勾选一个指标策略"}

            t0 = time.perf_counter()
            mode = settings.trading.mode
            open_positions = await self.db.get_open_positions(mode)
            pending_orders = await self.db.get_pending_orders(mode)
            busy_syms = {p["symbol"] for p in open_positions} | {o["symbol"] for o in pending_orders}
            blacklist = {s.upper() for s in settings.trading.symbol_blacklist}

            # Reuse provided scan or fresh radar scan (< 35 min), else run a fresh radar scan
            if precomputed_scan and precomputed_scan.get("all_scores"):
                scan_data = precomputed_scan
            else:
                latest_radar = await self.db.get_latest_radar_scan()
                radar_fresh = False
                if latest_radar and latest_radar.get("all_scores"):
                    try:
                        age_sec = (datetime.now(timezone.utc) - datetime.fromisoformat(latest_radar["timestamp"])).total_seconds()
                        radar_fresh = 0 <= age_sec < 2100
                        if mode != "paper" and latest_radar.get("data_source") in (None, "unavailable"):
                            radar_fresh = False
                    except (ValueError, TypeError):
                        radar_fresh = False
                scan_data = latest_radar if radar_fresh else await self.run_radar_scan()
            all_scores = scan_data.get("all_scores") or []

            pool = [
                c
                for c in all_scores
                if c.get("symbol") and c["symbol"] not in busy_syms and c["symbol"] not in blacklist
            ][:15]
            if not pool:
                return {"status": "empty_pool", "scanned": 0, "signals_found": [], "executed": None, "summary": "当前无可扫描候选币种（可能均已持仓）"}

            live_hub.set_node(
                "radar",
                "working",
                f"量化指标直驱引擎正在扫描 {len(pool)} 个热点币种 15m+1H+4H（8大战法+Regime滤网）...",
                model="Quant-Pro-Strategies",
                log_level="INFO",
            )

            from backend.market.indicators import summarize_timeframe

            sem = asyncio.Semaphore(6)
            detect_params = inspect.signature(detect_indicator_signals).parameters
            intel_params = inspect.signature(evaluate_binance_coin_intelligence).parameters

            async def scan_symbol(item: dict[str, Any]) -> dict[str, Any] | None:
                sym = item["symbol"]
                async with sem:
                    try:
                        async def _safe_get_4h() -> Any:
                            try:
                                return await self.market.get_klines(sym, "4h", 120)
                            except Exception:
                                return None

                        df15, df1h, df4h = await asyncio.gather(
                            self.market.get_klines(sym, "15m", 240),
                            self.market.get_klines(sym, "1h", 240),
                            _safe_get_4h(),
                        )
                        if "df_4h" in detect_params:
                            sigs = detect_indicator_signals(sym, df15, df1h, df_4h=df4h, enabled=enabled_flags)
                        else:
                            sigs = detect_indicator_signals(sym, df15, df1h, enabled=enabled_flags)
                        top_sig = summarize_symbol_confluence(sigs)
                        if not top_sig:
                            return None
                        atr_series = compute_atr(df1h, 14)
                        atr_1h = float(atr_series.iloc[-1]) if len(atr_series) and atr_series.iloc[-1] > 0 else float(top_sig["entry_price"]) * 0.012
                        deriv = await self.market.get_derivatives_metrics(sym)
                        if "df_1h" in intel_params:
                            intel_ok, final_score, intel_note = evaluate_binance_coin_intelligence(top_sig, item, deriv, df_1h=df1h)
                        else:
                            intel_ok, final_score, intel_note = evaluate_binance_coin_intelligence(top_sig, item, deriv)

                        h1_summary = summarize_timeframe(df1h, "1h")
                        regime_ctx = {
                            "regime": h1_summary.get("regime") or top_sig.get("market_regime", "RANGING"),
                            "signal_regime": top_sig.get("market_regime", "RANGING"),
                            "ker14": h1_summary.get("ker14"),
                            "chop14": h1_summary.get("chop14"),
                        }
                        return {
                            "symbol": sym,
                            "signal": top_sig,
                            "confluence_count": int(top_sig.get("confluence_count", 1)),
                            "radar_item": item,
                            "derivatives": deriv,
                            "atr_1h": atr_1h,
                            "regime_context": regime_ctx,
                            "intel_passed": intel_ok,
                            "final_score": final_score,
                            "intel_summary": intel_note,
                        }
                    except Exception as exc:
                        logger.debug("Indicator scan skipped %s: %s", sym, exc)
                        return None

            raw_hits = await asyncio.gather(*(scan_symbol(c) for c in pool))
            detected = [h for h in raw_hits if h is not None]
            passed = [h for h in detected if h["intel_passed"]]
            # Prioritize multi-strategy confluence (>= 2) first, then highest Binance-verified score
            passed.sort(key=lambda h: (h["confluence_count"] >= 2, h["confluence_count"], h["final_score"]), reverse=True)

            compact_found = [
                {
                    "symbol": h["symbol"],
                    "strategy": h["signal"]["strategy_cn"],
                    "confluence_count": h["confluence_count"],
                    "action": h["signal"]["action"],
                    "score": h["final_score"],
                    "intel_passed": h["intel_passed"],
                    "intel_summary": h["intel_summary"],
                    "tag": h["signal"]["tag"],
                }
                for h in detected
            ]

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if not passed:
                msg = (
                    f"扫完 {len(pool)} 币，捕捉 {len(detected)} 个指标形态但未通过币安资金面/流动性校验"
                    if detected
                    else f"扫完 {len(pool)} 币，暂未触发 8 大战法建仓信号"
                )
                live_hub.set_node(
                    "radar",
                    "done",
                    msg[:95],
                    detail=f"零 Token 消耗 · 下次 {settings.trading.indicator_scan_interval_minutes}m 自动复扫",
                    model="Quant-Pro-Strategies",
                    duration_ms=elapsed_ms,
                    log_level="INFO",
                )
                if force:
                    await self.db.log_event("INFO", "INDICATOR", msg, {"signals": compact_found})
                return {
                    "status": "no_signal",
                    "scanned": len(pool),
                    "signals_found": compact_found,
                    "executed": None,
                    "summary": msg,
                }

            best = passed[0]
            passed_multi = [h for h in passed if h["confluence_count"] >= 2]
            exec_mode = settings.trading.indicator_execution_mode
            sig_names = " · ".join(f"{h['symbol'].replace('USDT','')}({h['signal']['tag']})" for h in passed[:3])
            live_hub.set_node(
                "radar",
                "done",
                f"量化指标命中 {len(passed)} 个机会（{len(passed_multi)}个双共振）: {sig_names}"[:95],
                detail=f"首选 {best['symbol']} 评分 {best['final_score']} · {best['intel_summary'][:60]}",
                model="Quant-Pro-Strategies",
                duration_ms=elapsed_ms,
                log_level="INFO",
            )

            # Scheme B: Strict multi-strategy confluence only (>= 2 distinct strategies same direction)
            if exec_mode == "strict_confluence":
                if not passed_multi:
                    msg = f"扫完 {len(pool)} 币，捕捉 {len(passed)} 个单战法信号({best['symbol']})，未达「严格双战法共振」门槛，继续观望"
                    if force:
                        await self.db.log_event("INFO", "INDICATOR", msg, {"signals": compact_found})
                    return {
                        "status": "no_confluence",
                        "scanned": len(pool),
                        "signals_found": compact_found,
                        "executed": None,
                        "summary": msg,
                    }
                passed = passed_multi
                best = passed[0]

            # Scheme C (Smart Tiered) & Full AI Confirm:
            # - smart_tiered: >=2 confluence -> auto-direct immediately; 1-strategy -> hand off to 5-Agent AI Vision review!
            # - ai_confirm: all hits -> hand off to 5-Agent AI Vision review.
            should_delegate_ai = (exec_mode == "ai_confirm") or (exec_mode == "smart_tiered" and not passed_multi)
            if exec_mode == "smart_tiered" and passed_multi:
                passed = passed_multi
                best = passed[0]

            # Rolling OOS Strategy Alpha Decay Guard: auto-downgrade auto_direct -> AI review if PF < 0.85 over >=15 trades
            decay_downgraded = False
            decay_info: dict[str, Any] | None = None
            if not should_delegate_ai:
                decay_status = await self.get_strategy_decay_status(mode=mode)
                target_strat = best["signal"]["strategy"]
                s_decay = decay_status.get(target_strat)
                if s_decay and s_decay.get("degraded"):
                    should_delegate_ai = True
                    decay_downgraded = True
                    decay_info = s_decay
                    decay_msg = (
                        f"策略衰减熔断：{target_strat} 近 {s_decay['trades']} 笔实盘 PF={s_decay['profit_factor']} "
                        f"(< 0.85, 胜率 {s_decay['win_rate']}%)，已自动从直驱降级为 AI 投委会复核"
                    )
                    logger.warning(decay_msg)
                    await self.db.log_event("WARN", "ALPHA_DECAY", decay_msg, s_decay)
                    live_hub.emit("risk_executor", decay_msg, level="WARN")
                    now_alert_ts = time.time()
                    if (
                        settings.notify.notify_on_risk_halt
                        and (now_alert_ts - self._last_decay_alert_ts.get(target_strat, 0.0)) >= 3600
                    ):
                        self._last_decay_alert_ts[target_strat] = now_alert_ts
                        await self.notify.send_alert(
                            settings.notify,
                            f"策略 Alpha 衰减降级告警 | {target_strat}",
                            [decay_msg],
                            color="orange",
                        )

            if settings is not self.cfg_mgr.settings:
                return {"status": "skipped", "summary": "配置已更新，本轮指标信号作废", "executed": None}
            if should_delegate_ai:
                if settings.trading.paused:
                    return {
                        "status": "paused",
                        "scanned": len(pool),
                        "signals_found": compact_found,
                        "executed": None,
                        "summary": f"已发现 {best['symbol']}（{best['signal']['strategy_cn']}），但当前系统已暂停自动开单",
                    }
                now_ts = time.time()
                if not force and ((now_ts - self._last_indicator_ai_ts) < 900 or (now_ts - self._last_committee_ts) < 600):
                    msg = f"智能分级：{'衰减降级' if decay_downgraded else '单战法'}命中 {best['symbol']}（{best['signal']['strategy_cn']}），AI 复核 15 分钟冷却中，防高频消耗 Token"
                    live_hub.emit("radar", msg, level="INFO")
                    return {
                        "status": "ai_confirm_cooldown",
                        "scanned": len(pool),
                        "signals_found": compact_found,
                        "executed": None,
                        "alpha_decay_downgraded": decay_downgraded,
                        "decay_status": decay_info,
                        "summary": msg,
                    }

                priority_items: list[dict[str, Any]] = []
                for h in passed[: settings.trading.radar_top_k]:
                    enriched_item = dict(h["radar_item"])
                    sig_list = list(enriched_item.get("signals") or [])
                    hint = f"★指标触发:{h['signal']['strategy_cn']}|主动买盘{h['signal'].get('taker_buy_pct', 50)}%"
                    if hint not in sig_list:
                        sig_list.insert(0, hint)
                    enriched_item["signals"] = sig_list
                    priority_items.append(enriched_item)
                seen_s = {c["symbol"] for c in priority_items}
                for c in scan_data.get("top_candidates") or []:
                    if c["symbol"] not in seen_s and len(priority_items) < settings.trading.radar_top_k:
                        priority_items.append(c)
                        seen_s.add(c["symbol"])
                boosted_scan = dict(scan_data)
                boosted_scan["top_candidates"] = priority_items
                boosted_scan["review_inputs"] = [
                    {**h["signal"], "confidence": int(round(h["final_score"]))}
                    for h in passed[:min(3, settings.trading.radar_top_k)]
                ]
                if decay_downgraded:
                    trig = "indicator_decay_ai"
                    tier_key = "alpha_decay_ai_review"
                    tier_label = "Alpha衰减降级"
                elif exec_mode == "smart_tiered":
                    trig = "indicator_tier2_ai"
                    tier_key = "tier2_single_ai_review"
                    tier_label = "智能分级·单战法"
                else:
                    trig = "indicator_wakeup"
                    tier_key = "ai_confirm"
                    tier_label = "指标策略"
                await self.db.log_event(
                    "INFO",
                    "INDICATOR",
                    f"{tier_label}命中 {best['symbol']} ({best['signal']['strategy_cn']})，移交 5 智能体 AI 看图复核防假突破",
                    {"signals": compact_found, "decay_status": decay_info} if decay_info else {"signals": compact_found},
                )
                self._last_indicator_ai_ts = time.time()
                if not self._entry_allowed(settings):
                    return {"status": "paused", "summary": "控制状态已变化，跳过旧信号", "executed": None}
                comm_res = await self.run_committee_cycle(trigger_type=trig, precomputed_scan=boosted_scan)
                return {
                    "status": "delegated_to_ai",
                    "tier": tier_key,
                    "alpha_decay_downgraded": decay_downgraded,
                    "decay_status": decay_info,
                    "scanned": len(pool),
                    "signals_found": compact_found,
                    "committee_result": comm_res,
                    "executed": comm_res.get("execution_result"),
                    "summary": f"{tier_label}命中 {best['symbol']} ({best['signal']['strategy_cn']})，已移交 AI 看图复核: {comm_res.get('execution_summary', '')}",
                }

            # Direct Auto-Execution Tier (Scheme C Tier-1 >=2 Confluence, Scheme B Strict Confluence, or Scheme A Auto-Direct)
            if settings.trading.paused:
                return {
                    "status": "paused",
                    "scanned": len(pool),
                    "signals_found": compact_found,
                    "executed": None,
                    "summary": f"指标命中 {best['symbol']}（{best['signal']['strategy_cn']}，综合 {best['final_score']} 分），因已暂停自动开单未下单",
                }

            btc_guard = await self._compute_btc_guard_context()
            macro_blackout = (
                self.news_svc.check_macro_blackout(window_minutes=settings.risk.macro_blackout_minutes)
                if settings.risk.macro_blackout_enabled
                else None
            )

            async with self._order_exec_lock:
                if not self._entry_allowed(settings):
                    return {"status": "paused", "summary": "控制状态已变化，停止开仓", "executed": None}
                account_summary = await self.get_account_summary()
                acc_row = await self.db.ensure_account(mode, settings.trading.initial_paper_balance)
                open_positions = await self.db.get_open_positions(mode)
                pending_orders = await self.db.get_pending_orders(mode)

                chosen_hit = best
                chosen_decision: dict[str, Any] | None = None
                chosen_audit = None

                audit_params = inspect.signature(self.risk.audit_decision).parameters
                for cand in passed[:3]:
                    s_obj = cand["signal"]
                    c_sym = cand["symbol"]
                    if decay_status.get(s_obj["strategy"], {}).get("degraded"):
                        continue  # A fallback candidate must also clear the decay gate.
                    c_dec = {
                        "action": s_obj["action"],
                        "symbol": c_sym,
                        "order_type": s_obj.get("order_type", "MARKET"),
                        "selected_strategy": s_obj["strategy"],
                        "market_regime": s_obj.get("market_regime", "RANGING"),
                        "entry_price": s_obj["entry_price"],
                        "stop_loss": s_obj["stop_loss"],
                        "take_profit_1": s_obj["take_profit_1"],
                        "take_profit_2": s_obj["take_profit_2"],
                        "confidence": int(round(cand["final_score"])),
                        "indicator_direct": True,
                        "reasoning": (
                            f"[经典指标直驱 · {s_obj['strategy_cn']}] {s_obj['reason']} | "
                            f"币安合约情报: {cand['intel_summary']} (综合评分 {cand['final_score']}/100)"
                        ),
                    }
                    sym_cd = await self.db.get_recent_symbol_loss(mode, c_sym, settings.risk.symbol_loss_cooldown_hours)
                    daily_closes = await self._get_daily_closes(c_sym)
                    quote = await self._entry_quote(settings, c_sym, c_dec["action"],
                                                    float(cand["derivatives"].get("mark_price") or s_obj["entry_price"]))
                    source = s_obj.get("data_source") or "unavailable"
                    if mode != "paper":
                        source = worst_data_source(source, cand["derivatives"].get("source"))
                    audit_kwargs: dict[str, Any] = {
                        "settings": settings,
                        "decision": c_dec,
                        "account_state": acc_row,
                        "equity": account_summary["equity"],
                        "available_balance": account_summary["available_balance"],
                        "open_positions": open_positions,
                        "pending_orders": pending_orders,
                        "current_price": quote,
                        "atr_1h": float(cand["atr_1h"]),
                        "macro_blackout": macro_blackout,
                        "btc_guard_context": btc_guard,
                        "funding_rate_pct": cand["derivatives"].get("funding_rate_pct"),
                        "symbol_cooldown_info": sym_cd,
                        "data_source": source,
                        "daily_closes": daily_closes,
                    }
                    if "regime_context" in audit_params and settings.trading.regime_filter_enabled:
                        audit_kwargs["regime_context"] = cand.get("regime_context")
                    c_audit = self.risk.audit_decision(**audit_kwargs)
                    if c_audit.approved and c_audit.sized_order and mode != "paper":
                        c_audit.sized_order["quote_monotonic"] = time.monotonic()
                    if chosen_audit is None:
                        chosen_hit, chosen_decision, chosen_audit = cand, c_dec, c_audit
                    if c_audit.approved:
                        chosen_hit, chosen_decision, chosen_audit = cand, c_dec, c_audit
                        break

                assert chosen_decision is not None and chosen_audit is not None
                sym = chosen_hit["symbol"]
                sig = chosen_hit["signal"]
                deriv = chosen_hit["derivatives"]
                action = chosen_decision["action"]

                # Avoid spamming committee_sessions every 5 min with identical blocked signal during background scans
                reject_key = (sym, sig["strategy"], sig["side"])
                now_ts = time.time()
                if not chosen_audit.approved and not force and (now_ts - self._last_indicator_reject.get(reject_key, 0.0)) < 1800:
                    msg = f"指标信号 {sym}({sig['strategy_cn']}) 仍被风控拦截: {chosen_audit.rejection_reason}"
                    live_hub.set_node("risk_executor", "blocked", msg[:95], log_level="WARN")
                    return {
                        "status": "risk_blocked_dedup",
                        "scanned": len(pool),
                        "signals_found": compact_found,
                        "risk_passed": False,
                        "executed": None,
                        "summary": msg,
                    }
                if not chosen_audit.approved:
                    self._last_indicator_reject[reject_key] = now_ts

                exec_summary = f"指标直驱被铁血风控拦截: {chosen_audit.rejection_reason}" if not chosen_audit.approved else "准备执行指标直驱开单..."
                session_id = await self.db.save_committee_session(
                    {
                        "mode": mode,
                        "trigger_type": "indicator_direct",
                        "candidate_symbols": [h["symbol"] for h in passed[:4]],
                        "chosen_symbol": sym,
                        "market_regime": chosen_decision["market_regime"],
                        "selected_strategy": sig["strategy"],
                        "action": action,
                        "confidence": chosen_decision["confidence"],
                        "chart_paths": {},
                        "technical_reports": {
                            sym: {
                                "bias": "BULLISH" if sig["side"] == "LONG" else "BEARISH",
                                "tech_score": sig["confidence"],
                                "chart_pattern": sig["strategy_cn"],
                                "ideal_entry_zone": f"现价 {sig['entry_price']:g}（VWAP={sig.get('vwap', '-')} · 主动买盘={sig.get('taker_buy_pct', 50)}%）",
                                "summary": sig["reason"],
                            }
                        },
                        "derivatives_reports": {
                            sym: {
                                "flow_bias": "BULLISH" if sig["side"] == "LONG" else "BEARISH",
                                "crowding_risk": "LOW" if chosen_hit["intel_passed"] else "HIGH",
                                "oi_interpretation": f"4H OI变化: {deriv.get('oi_change_4h_pct', '--')}% · 资金费率: {deriv.get('funding_rate_pct', '--')}%",
                                "tokenomics_note": f"24H成交额 ${chosen_hit['radar_item'].get('quote_volume_24h', 0) / 1e6:.1f}M · 流通率 {chosen_hit['radar_item'].get('circulating_ratio', 1.0) * 100:.0f}%",
                                "summary": chosen_hit["intel_summary"],
                            }
                        },
                        "news_report": {
                            "macro_regime": "BLACKOUT" if (macro_blackout and macro_blackout.get("active")) else "NORMAL",
                            "sentiment_score": 0,
                            "event_risk_warning": "宏观数据禁开窗生效" if (macro_blackout and macro_blackout.get("active")) else "无重大宏观禁开事件",
                            "summary": f"经典指标直驱引擎（零 LLM Token 消耗，全程遵循铁血风控与 {btc_guard.get('summary', '')}）",
                        },
                        "challenger_report": {
                            "overall_risk_level": "LOW" if chosen_audit.approved else "HIGH",
                            "top_threats": [chosen_audit.rejection_reason] if not chosen_audit.approved else ["已通过币安流动性/费率/OI/主动买盘及 BTC 趋势校验"],
                            "recommended_caution": "严格执行交易所硬止损 + TP1 移保本 + ATR 动态追踪止盈 + 持仓哨兵监控",
                        },
                        "chief_decision": chosen_decision,
                        "risk_passed": chosen_audit.approved,
                        "risk_audit": chosen_audit.to_dict(),
                        "execution_summary": exec_summary,
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                        "models_used": {"technical_vision": "Quant-8-Indicator", "derivatives_flow": "Binance-Live-Intel", "chief_trader": "Auto-Direct-Engine"},
                        "token_usage": {"total_tokens": 0},
                    }
                )

                exec_res: dict[str, Any] | None = None
                if chosen_audit.approved and chosen_audit.sized_order:
                    if not self._entry_allowed(settings):
                        return {"status": "paused", "summary": "控制状态已变化，旧信号作废", "executed": None}
                    if mode == "paper":
                        exec_res = await self.paper_broker.execute_order(
                            settings, chosen_audit.sized_order, float(chosen_audit.sized_order["entry_price"]), decision_id=session_id
                        )
                    else:
                        exec_res = await self.binance_broker.execute_order(
                            settings, mode, chosen_audit.sized_order, decision_id=session_id
                        )
                    exec_summary = exec_res.get("summary", exec_summary)
                    conn = await self.db._connect()
                    try:
                        await conn.execute(
                            "UPDATE committee_sessions SET execution_summary = ? WHERE id = ?",
                            (exec_summary, session_id),
                        )
                        await conn.commit()
                    finally:
                        await conn.close()

            if chosen_audit.approved and chosen_audit.sized_order:
                if mode == "paper":
                    s_after = await self.paper_broker.get_account_summary(settings)
                    await self.db.add_equity_snapshot(
                        "paper",
                        s_after["wallet_balance"],
                        s_after["unrealized_pnl"],
                        s_after["equity"],
                        len(await self.db.get_open_positions("paper")),
                    )

                if settings.notify.notify_on_trade:
                    so = chosen_audit.sized_order
                    color = "green" if so.get("side") == "LONG" else "red"
                    lines = [
                        f"**引擎**: `经典指标直驱` | **战法**: `{sig['strategy_cn']}` | **模式**: `{mode.upper()}`",
                        f"**执行结果**: {exec_summary}",
                        f"**点位**: 入场 `{so.get('entry_price')}` | 止损 `{so.get('stop_loss')}` | TP1 `{so.get('tp1_price')}` | TP2 `{so.get('tp2_price')}`",
                        f"**风控核算**: 杠杆 `{so.get('leverage', 1)}x` | 盈亏比 `{so.get('rr_ratio', 0)}:1` | 主动买盘 `{sig.get('taker_buy_pct', 50)}%`",
                        f"**触发依据**: {sig['reason']}",
                        f"**币安资金面**: {chosen_hit['intel_summary']}",
                    ]
                    await self.notify.send_alert(
                        settings.notify,
                        f"指标直驱开单 | {sym} {so.get('side', '')} ({sig['strategy_cn']})",
                        lines,
                        color=color,
                    )

            live_hub.set_node(
                "risk_executor",
                "done" if chosen_audit.approved else "blocked",
                exec_summary[:95],
                detail=f"指标直驱 · {sig['strategy_cn']} · 20s 实时盯盘守护中",
                log_level="INFO" if chosen_audit.approved else "WARN",
            )
            await self.db.log_event(
                "INFO" if chosen_audit.approved else "WARN",
                "INDICATOR",
                f"指标直驱 #{session_id} | {action} {sym} ({sig['strategy_cn']}) | 风控: {'通过' if chosen_audit.approved else '拦截'} | {exec_summary}",
            )
            return {
                "status": "executed" if chosen_audit.approved else "risk_blocked",
                "session_id": session_id,
                "scanned": len(pool),
                "signals_found": compact_found,
                "chosen_symbol": sym,
                "action": action,
                "strategy": sig["strategy_cn"],
                "risk_passed": chosen_audit.approved,
                "execution_summary": exec_summary,
                "executed": exec_res,
                "summary": exec_summary,
            }

    async def run_full_cycle(self) -> dict[str, Any]:
        """Unified 1-click pipeline: 1) Top-N Radar -> 2) 8-Strategy Indicator Engine -> 3) 5-Agent AI Committee."""
        settings = self.cfg_mgr.settings
        scan = await self.run_radar_scan()
        if settings is not self.cfg_mgr.settings:
            return {"status": "skipped", "summary": "配置已更新，旧扫描作废"}
        uni_size = int(scan.get("universe_size") or 0)

        ind_res: dict[str, Any] | None = None
        if settings.trading.indicator_engine_enabled:
            try:
                ind_res = await self.run_indicator_strategy_scan(force=True, precomputed_scan=scan)
            except LLMCallError as exc:
                return {
                    "status": "partial_llm_error",
                    "stage": "indicator_ai_review_error",
                    "universe_size": uni_size,
                    "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                    "indicator": None,
                    "committee": None,
                    "session_id": None,
                    "llm_error": str(exc),
                    "summary": f"雷达({uni_size}币)已完成，单战法移交 AI 看图复核时模型调用失败：{exc}",
                }
            st = ind_res.get("status")
            if st == "executed":
                return {
                    "status": "indicator_executed",
                    "stage": "indicator_direct",
                    "universe_size": uni_size,
                    "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                    "indicator": ind_res,
                    "committee": None,
                    "session_id": ind_res.get("session_id"),
                    "summary": f"全流程完成：雷达({uni_size}币) → 指标直驱已直接出单（{ind_res.get('execution_summary', '')}），已跳过重复 AI 会诊",
                }
            if st == "delegated_to_ai":
                comm_res = ind_res.get("committee_result") or {}
                if comm_res.get("skipped"):
                    reason = comm_res.get("reason") or "未知原因"
                    return {
                        "status": "committee_skipped",
                        "stage": "indicator_ai_confirm",
                        "universe_size": uni_size,
                        "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                        "indicator": ind_res,
                        "committee": comm_res,
                        "session_id": None,
                        "skipped_reason": reason,
                        "summary": f"雷达({uni_size}币)与指标扫描已完成，{comm_res.get('execution_summary') or reason}",
                    }
                return {
                    "status": "committee_completed",
                    "stage": "indicator_ai_confirm",
                    "universe_size": uni_size,
                    "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                    "indicator": ind_res,
                    "committee": comm_res,
                    "session_id": comm_res.get("session_id"),
                    "summary": f"全流程完成：雷达({uni_size}币) → {ind_res.get('summary', '')}",
                }

        # Step 3: Fall through seamlessly to 5-Agent AI Vision Committee using the fresh radar scan
        if settings is not self.cfg_mgr.settings:
            return {"status": "skipped", "summary": "配置已更新，旧扫描作废"}
        try:
            comm_res = await self.run_committee_cycle(trigger_type="manual_full", precomputed_scan=scan)
            if comm_res.get("skipped"):
                reason = comm_res.get("reason") or "未知原因"
                return {
                    "status": "committee_skipped",
                    "stage": "full_committee",
                    "universe_size": uni_size,
                    "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                    "indicator": ind_res,
                    "committee": comm_res,
                    "session_id": None,
                    "skipped_reason": reason,
                    "summary": f"雷达({uni_size}币)与指标扫描已完成，{comm_res.get('execution_summary') or reason}",
                }
            return {
                "status": "committee_completed",
                "stage": "full_committee",
                "universe_size": uni_size,
                "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                "indicator": ind_res,
                "committee": comm_res,
                "session_id": comm_res.get("session_id"),
                "summary": f"全流程完成：雷达({uni_size}币) → 8大指标巡检 → AI 会诊 #{comm_res.get('session_id')}：{comm_res.get('execution_summary', '')}",
            }
        except LLMCallError as exc:
            return {
                "status": "partial_llm_error",
                "stage": "radar_and_indicator_only",
                "universe_size": uni_size,
                "radar": {"universe_size": uni_size, "btc_price": scan.get("btc_price", 0.0)},
                "indicator": ind_res,
                "committee": None,
                "session_id": ind_res.get("session_id") if ind_res else None,
                "llm_error": str(exc),
                "summary": f"雷达({uni_size}币)与指标扫描已完成，但 AI 投委会调用失败：{exc}",
            }

    async def scheduled_position_guard_job(self) -> None:
        settings = self.cfg_mgr.settings
        if not settings.trading.position_guard_enabled:
            return
        if self._committee_lock.locked() or self._guard_lock.locked():
            return
        try:
            await self.run_position_guard(force=False)
        except Exception as exc:
            logger.warning("Position guard job warning: %s", exc)

    async def run_position_guard(self, force: bool = False) -> dict[str, Any]:
        """High-frequency position monitor: 1m zero-cost quant sentinel + N-min fast AI review."""
        async with self._guard_lock:
            settings = self.cfg_mgr.settings
            mode = settings.trading.mode
            open_positions = await self.db.get_open_positions(mode)
            if not open_positions:
                return {"status": "no_positions", "checked": 0, "actions": [], "summary": "当前空仓，持仓哨兵待命中"}

            inspection = await self.position_guard.inspect_positions(open_positions)
            now_ts = time.time()
            elapsed = now_ts - self._last_guard_ai_ts
            interval_sec = max(60, int(settings.trading.position_guard_interval_minutes) * 60)
            fast_wakeup = bool(settings.trading.position_guard_fast_trigger and inspection["any_anomaly"] and elapsed >= 55)

            if not force and elapsed < interval_sec and not fast_wakeup:
                return {
                    "status": "quant_ok",
                    "checked": len(open_positions),
                    "anomalies": inspection["anomalies"],
                    "actions": [],
                    "summary": f"1m 量化巡检正常（{len(open_positions)} 仓安全，等待下次 {settings.trading.position_guard_interval_minutes}m AI 复查）",
                }

            syms_label = " / ".join(p["symbol"].replace("USDT", "") for p in open_positions)
            trigger_tag = "急变秒级唤醒" if fast_wakeup and not force else ("手动体检" if force else f"{settings.trading.position_guard_interval_minutes}m 定时巡检")
            live_hub.set_node(
                "risk_executor",
                "working",
                f"持仓 AI 哨兵（{trigger_tag}）正在扫描 {syms_label} 5m/15m 盘口异动...",
                log_level="INFO",
            )
            try:
                ai_out = await self.position_guard.evaluate_with_ai(settings, open_positions, inspection)
            except Exception as exc:
                live_hub.set_node("risk_executor", "error", f"持仓哨兵调用失败: {str(exc)[:85]}", log_level="ERROR")
                raise

            self._last_guard_ai_ts = time.time()
            pos_map = {p["symbol"]: p for p in open_positions}
            executed_actions: list[dict[str, Any]] = []
            handled_syms: set[str] = set()

            for dec in ai_out.get("decisions", []):
                sym = str(dec.get("symbol", "")).upper().strip()
                if not sym or sym in handled_syms:
                    continue
                pos = pos_map.get(sym)
                if not pos:
                    continue
                handled_syms.add(sym)
                act = str(dec.get("action", "HOLD")).upper().strip()
                conf = int(dec.get("confidence", 0) or 0)
                reason = str(dec.get("reason", "")).strip() or "短线结构异动"
                snap = inspection["snapshots"].get(sym, {})
                current_price = float(snap.get("tf_5m", {}).get("price") or pos["mark_price"])
                atr_15m = float(snap.get("tf_15m", {}).get("atr14") or current_price * 0.005)
                atr_1h = float(snap.get("tf_1h", {}).get("atr14") or current_price * 0.012)
                has_anomaly = sym in inspection["anomalies"]
                entry_px = float(pos.get("entry_price") or current_price)
                move_pct = (
                    ((current_price - entry_px) / entry_px * 100.0)
                    if pos["side"] == "LONG"
                    else ((entry_px - current_price) / entry_px * 100.0)
                ) if entry_px > 0 else 0.0

                if act == "HOLD":
                    executed_actions.append({"symbol": sym, "action": "HOLD", "reason": reason})
                    continue

                if act == "TIGHTEN_SL":
                    new_sl = float(dec.get("new_stop_loss") or 0.0)
                    old_sl = float(pos["stop_loss"])
                    min_gap = max(current_price * 0.0025, 0.5 * atr_15m)
                    in_cooldown = (not force) and ((time.time() - self._last_tighten_ts.get(sym, 0.0)) < 300.0)
                    valid_tighten = (
                        move_pct > 0.2
                        and not in_cooldown
                        and (
                            (pos["side"] == "LONG" and old_sl < new_sl <= current_price - min_gap)
                            or (pos["side"] == "SHORT" and current_price + min_gap <= new_sl < old_sl)
                        )
                    )
                    if not valid_tighten:
                        executed_actions.append({"symbol": sym, "action": "HOLD", "reason": f"收紧止损点位 {new_sl:g} 未通过盈利/0.5xATR距离/冷却校验，保持原止损"})
                        continue
                    self._last_tighten_ts[sym] = time.time()
                    async with self._order_exec_lock:
                        latest = await self.db.get_position(pos["id"])
                        if not latest or latest["status"] != "OPEN" or settings is not self.cfg_mgr.settings:
                            continue
                        pos = latest
                        if mode == "paper":
                            await self.db.update_position(pos["id"], stop_loss=round(new_sl, 6))
                            summary = f"[PAPER] 持仓哨兵已将 {sym} 硬止损收紧至 {new_sl:g}（{reason}）"
                        else:
                            upd = await self.binance_broker.update_stop_loss(settings, mode, pos, new_sl)
                            summary = f"{upd['summary']}（{reason}）"
                    live_hub.emit("risk_executor", summary, level="INFO")
                    await self.db.log_event("INFO", "GUARD", summary, dec)
                    if settings.notify.notify_on_trade:
                        await self.notify.send_alert(settings.notify, f"持仓哨兵锁盈 | {sym}", [summary], color="blue")
                    executed_actions.append({"symbol": sym, "action": "TIGHTEN_SL", "new_stop_loss": new_sl, "summary": summary})
                    continue

                if act in ("CLOSE_NOW", "FLIP_REVERSE"):
                    # Anti-panic guard: without hard 15m/BTC/time-stop anomalies, require >=10m age AND conf >=88
                    age_sec = 999.0
                    try:
                        age_sec = (datetime.now(timezone.utc) - datetime.fromisoformat(pos["opened_at"])).total_seconds()
                    except Exception:
                        pass
                    if not force and not has_anomaly and (age_sec < 600 or conf < 88):
                        executed_actions.append(
                            {
                                "symbol": sym,
                                "action": "HOLD",
                                "reason": "无 15m/BTC/超时硬异动且置信度未达 88，禁止哨兵恐慌早平，交由硬止损与止盈处理",
                            }
                        )
                        continue

                    close_reason = f"AI 持仓哨兵平仓 ({reason})"
                    async with self._order_exec_lock:
                        latest = await self.db.get_position(pos["id"])
                        if not latest or latest["status"] != "OPEN" or settings is not self.cfg_mgr.settings:
                            continue
                        if mode == "paper":
                            close_res = await self.paper_broker.close_position(settings, pos["id"], current_price, reason=close_reason)
                            self.schedule_post_trade_review(pos["id"], close_res.get("lesson_id"))
                        else:
                            close_res = await self.binance_broker.close_symbol_market(settings, mode, sym, reason=close_reason)
                            for pid, lid in zip(close_res.get("position_ids", []), close_res.get("lesson_ids", [])):
                                self.schedule_post_trade_review(pid, lid)
                    close_summary = close_res.get("summary", close_reason)
                    live_hub.emit("risk_executor", close_summary, level="WARN")
                    await self.db.log_event("WARN", "GUARD", close_summary, dec)

                    reverse_summary = ""
                    can_reverse = (
                        act == "FLIP_REVERSE"
                        and settings.trading.position_guard_allow_reverse
                        and not settings.trading.paused
                        and conf >= 80
                        and (time.time() - self._last_reverse_ts.get(sym, 0.0)) >= 900
                    )
                    if can_reverse:
                        async with self._order_exec_lock:
                            if not self._entry_allowed(settings):
                                continue
                            rev_action = "OPEN_SHORT" if pos["side"] == "LONG" else "OPEN_LONG"
                            rev_dec = {
                                "action": rev_action,
                                "symbol": sym,
                                "order_type": "MARKET",
                                "selected_strategy": "GUARD_REVERSE",
                                "market_regime": "VOLATILE_REVERSAL",
                                "entry_price": current_price,
                                "stop_loss": float(dec.get("reverse_stop_loss") or 0.0),
                                "take_profit_1": float(dec.get("reverse_tp1") or 0.0),
                                "take_profit_2": float(dec.get("reverse_tp2") or 0.0),
                                "confidence": conf,
                                "reasoning": f"AI 持仓哨兵确认反转反手: {reason}",
                            }
                            acc_summary = await self.get_account_summary()
                            acc_row = await self.db.ensure_account(mode, settings.trading.initial_paper_balance)
                            rem_open = await self.db.get_open_positions(mode)
                            rem_pending = await self.db.get_pending_orders(mode)
                            btc_guard = await self._compute_btc_guard_context()
                            macro_blackout = (
                                self.news_svc.check_macro_blackout(window_minutes=settings.risk.macro_blackout_minutes)
                                if settings.risk.macro_blackout_enabled
                                else None
                            )
                            sym_cooldown = await self.db.get_recent_symbol_loss(
                                mode, sym, settings.risk.symbol_loss_cooldown_hours
                            )
                            funding_pct = snap.get("funding_rate_pct")
                            daily_closes = await self._get_daily_closes(sym)
                            current_price = await self._entry_quote(settings, sym, rev_action, current_price)
                            audit = self.risk.audit_decision(
                                settings=settings,
                                decision=rev_dec,
                                account_state=acc_row,
                                equity=acc_summary["equity"],
                                available_balance=acc_summary["available_balance"],
                                open_positions=rem_open,
                                pending_orders=rem_pending,
                                current_price=current_price,
                                atr_1h=atr_1h,
                                macro_blackout=macro_blackout,
                                btc_guard_context=btc_guard,
                                funding_rate_pct=funding_pct,
                                symbol_cooldown_info=sym_cooldown,
                                data_source=snap.get("data_source") or "unavailable",
                                daily_closes=daily_closes,
                            )
                            if audit.approved and audit.sized_order and self._entry_allowed(settings):
                                if mode != "paper":
                                    audit.sized_order["quote_monotonic"] = time.monotonic()
                                if mode == "paper":
                                    rev_res = await self.paper_broker.execute_order(settings, audit.sized_order, current_price)
                                else:
                                    rev_res = await self.binance_broker.execute_order(settings, mode, audit.sized_order)
                                self._last_reverse_ts[sym] = time.time()
                                reverse_summary = f" -> 反手开仓成功: {rev_res.get('summary', '')}"
                                live_hub.emit("risk_executor", f"{sym} 反手开单已执行: {rev_res.get('summary', '')}", level="INFO")
                                await self.db.log_event("INFO", "GUARD_REVERSE", rev_res.get("summary", ""), audit.sized_order)
                            else:
                                reverse_summary = f" -> 反手被硬风控拦截: {audit.rejection_reason}"
                                live_hub.emit("risk_executor", f"{sym} 反手未通过风控: {audit.rejection_reason}", level="WARN")

                    if settings.notify.notify_on_trade:
                        await self.notify.send_alert(
                            settings.notify,
                            f"持仓哨兵紧急处理 | {sym}",
                            [close_summary + reverse_summary, f"**AI 依据**: {reason}"],
                            color="orange",
                        )
                    executed_actions.append(
                        {
                            "symbol": sym,
                            "action": act,
                            "summary": close_summary + reverse_summary,
                            "reason": reason,
                        }
                    )

            brief = (
                " · ".join(f"{a['symbol'].replace('USDT','')}:{a['action']}" for a in executed_actions)
                if executed_actions
                else f"已复查 {len(open_positions)} 仓，均维持持有"
            )
            live_hub.set_node(
                "risk_executor",
                "done",
                f"持仓哨兵({trigger_tag})完成: {brief}"[:95],
                detail=f"{ai_out.get('market_pulse', '')[:75]} ({ai_out.get('model', '')})",
                duration_ms=ai_out.get("latency_ms", 0),
                log_level="INFO",
            )
            return {
                "status": "evaluated",
                "trigger": trigger_tag,
                "checked": len(open_positions),
                "market_pulse": ai_out.get("market_pulse", ""),
                "model": ai_out.get("model", ""),
                "actions": executed_actions,
                "summary": f"持仓体检完成（{brief}）",
            }

    async def _committee_skipped(self, reason: str, trigger_type: str, *, timed_out: bool = False) -> dict[str, Any]:
        """Normalized, loudly-reported committee skip.

        Previously skips (token-budget熔断, ledger failure, timeout, score gate)
        returned a bare {"skipped": True} that run_full_cycle swallowed into a
        "全流程完成 #None" summary with agents still showing 待命 — indistinguishable
        from the committee never starting. Every skip now lands in the event log
        and the live telemetry stream with its reason.
        """
        logger.warning("Committee skipped (%s): %s", trigger_type, reason)
        status = "AI 投委会已超时" if timed_out else "AI 投委会未启动"
        summary = f"{status}：{reason}"
        await self.db.log_event("WARN", "COMMITTEE", f"{status}（{trigger_type}）：{reason}")
        live_hub.emit("chief_trader", summary[:160], level="WARN")
        return {
            "skipped": True,
            "reason": reason,
            "session_id": None,
            "action": "HOLD",
            "execution_summary": summary,
        }

    async def run_committee_cycle(
        self,
        trigger_type: str = "manual",
        demo_mode: bool = False,
        precomputed_scan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full pipeline: L1 Radar -> 5-Agent Vision Committee -> Hard Risk Audit -> Broker Execution -> Notify."""
        requested_settings = self.cfg_mgr.settings
        if self._committee_lock.locked():
            live_hub.emit("chief_trader", f"投委会忙碌中（上一轮未结束），{trigger_type} 触发已排队等待", level="WARN")
            await self.db.log_event("WARN", "COMMITTEE", f"投委会忙碌，{trigger_type} 触发排队等待上一轮结束")
        async with self._committee_lock:
            if trigger_type in ("scheduled_1h", "alert_wakeup") and (time.time() - self._last_committee_ts) < 300:
                logger.info("Skipping duplicate %s committee run (last run < 5m ago)", trigger_type)
                return await self._committee_skipped("刚刚完成一轮 AI 会诊，自动跳过重复触发", trigger_type)
            settings = self.cfg_mgr.settings
            if settings is not requested_settings:
                return await self._committee_skipped("配置已变化，排队中的会诊已失效", trigger_type)
            mode = settings.trading.mode
            if demo_mode and mode != "paper":
                raise RuntimeError("实盘/测试网模式下禁止执行演示演练。")
            # 4.7 Daily token budget circuit breaker & radar score gate on scheduled runs
            today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if self._daily_tokens_date != today_utc:
                self._daily_tokens_date = today_utc
            try:
                self._daily_tokens_used = int(self.committee.client.daily_token_usage().get("total_tokens") or 0)
            except Exception as exc:
                logger.error("Token budget ledger unreadable, fail-closed: %s", exc)
                return await self._committee_skipped("Token 预算账本读取失败，fail-closed 跳过本轮 AI 会诊", trigger_type)
            # daily_token_budget <= 0 means uncapped (usage still recorded).
            if (
                not demo_mode
                and settings.trading.daily_token_budget > 0
                and self._daily_tokens_used >= settings.trading.daily_token_budget
            ):
                msg = f"今日 LLM Token 消耗已达上限 ({self._daily_tokens_used}/{settings.trading.daily_token_budget})，自动熔断跳过本轮 AI 会诊"
                logger.warning(msg)
                return await self._committee_skipped(msg, trigger_type)

            scan = precomputed_scan or await self.run_radar_scan()
            open_positions = await self.db.get_open_positions(mode)
            top_cands = scan.get("top_candidates") or []
            top_score = max((float(c.get("score") or 0.0) for c in top_cands), default=0.0)
            if (
                trigger_type == "scheduled_1h"
                and not demo_mode
                and not open_positions
                and top_score < settings.trading.committee_min_radar_score
            ):
                return await self._committee_skipped(
                    f"雷达最高分 {top_score:.1f} < 门槛 {settings.trading.committee_min_radar_score:.1f}，节省 Token 跳过定时会诊",
                    trigger_type,
                )

            btc_context = {
                "btc_price": scan["btc_price"],
                "btc_change_24h_pct": scan["btc_change_24h"],
                "market_source": scan.get("data_source", "unavailable"),
            }
            account_summary = await self.get_account_summary()
            pending_orders = await self.db.get_pending_orders(mode)
            recent_lessons = await self.db.get_recent_lessons(mode, limit=10)

            t_convene = time.perf_counter()
            try:
                committee_out = await asyncio.wait_for(
                    self.committee.convene(
                        settings=settings,
                        candidates=top_cands,
                        btc_context=btc_context,
                        account_summary=account_summary,
                        open_positions=open_positions,
                        pending_orders=pending_orders,
                        recent_lessons=recent_lessons,
                        demo_mode=demo_mode,
                    ),
                    timeout=float(settings.trading.committee_timeout_seconds),
                )
            except asyncio.TimeoutError:
                limit = settings.trading.committee_timeout_seconds
                working = []
                for nid in ("technical_vision", "derivatives_flow", "news_macro", "risk_challenger", "chief_trader"):
                    node = live_hub.nodes[nid]
                    if node["status"] == "working":
                        working.append(node["name"])
                        live_hub.set_node(nid, "error", f"会诊超过 {limit}s，已中止 (HOLD)",
                                          detail=node.get("task") or "", duration_ms=0)
                live_hub.set_phase("MONITORING")
                stage = "、".join(working) or "会诊准备"
                err_msg = f"全轮 {limit}s 用尽，{stage}未完成，本轮观望 (HOLD)"
                return await self._committee_skipped(err_msg, trigger_type, timed_out=True)
            except LLMCallError as exc:
                await self.db.log_event("ERROR", "LLM", str(exc))
                raise

            # token usage persisted by llm_client ledger; no in-memory double count

            decision = dict(committee_out["chief_decision"])
            # Record inputs even when the chief chooses HOLD. No retrospective LLM calls.
            if scan.get("review_inputs"):
                decision["review_inputs"] = [s for s in scan["review_inputs"]
                                             if s["symbol"] in committee_out["candidate_symbols"]]
            if demo_mode:
                decision = dict(decision, demo_mode=True)
            chosen_symbol = str(decision.get("symbol", "")).upper().strip()
            action = str(decision.get("action", "HOLD")).upper().strip()
            # 4.8 Decision freshness & live mark price refresh before execution
            if (time.perf_counter() - t_convene) > 120.0 and action in ("OPEN_LONG", "OPEN_SHORT"):
                decision = dict(decision, action="HOLD", reasoning="投委会耗时超 120s 决策过期，fail-closed 转为观望 HOLD")
                action = "HOLD"

            sym_bundle = committee_out["sym_bundles"].get(chosen_symbol)
            if sym_bundle:
                current_price = float(sym_bundle["tf_1h"]["price"])
                atr_1h = float(sym_bundle["tf_1h"]["atr14"])
            elif chosen_symbol:
                prices = await self.market.get_mark_prices([chosen_symbol])
                current_price = prices.get(chosen_symbol, 0.0)
                atr_1h = current_price * 0.012
            else:
                current_price = 0.0
                atr_1h = 0.0


            # Deterministic Hard Risk Audit
            live_hub.set_phase("EXECUTING")
            live_hub.set_node(
                "risk_executor",
                "working",
                f"硬风控官正在审查 {action} {chosen_symbol}（全套职业风控红线 + 防爆仓护盾）...",
                model="Deterministic Guard",
                log_level="INFO",
            )
            btc_guard = await self._compute_btc_guard_context() if action in ("OPEN_LONG", "OPEN_SHORT") else None
            funding_pct = (
                sym_bundle["derivatives"].get("funding_rate_pct")
                if sym_bundle and isinstance(sym_bundle.get("derivatives"), dict)
                else None
            )
            sym_cooldown = (
                await self.db.get_recent_symbol_loss(mode, chosen_symbol, settings.risk.symbol_loss_cooldown_hours)
                if chosen_symbol and action in ("OPEN_LONG", "OPEN_SHORT")
                else None
            )
            tf1h_info = sym_bundle.get("tf_1h") if isinstance(sym_bundle, dict) else None
            regime_ctx = (
                {
                    "regime": tf1h_info.get("regime") or decision.get("market_regime", "RANGING"),
                    "ker14": tf1h_info.get("ker14"),
                    "chop14": tf1h_info.get("chop14"),
                }
                if isinstance(tf1h_info, dict)
                else None
            )
            async with self._order_exec_lock:
                # Re-fetch fresh account, positions, and pending orders after the 15~25s LLM call to prevent race double-opens
                opening = action in ("OPEN_LONG", "OPEN_SHORT")
                if settings is not self.cfg_mgr.settings or (opening and not self._entry_allowed(settings)):
                    return await self._committee_skipped("系统已暂停或配置变更，旧决策失效", trigger_type)
                account_summary = await self.get_account_summary()
                acc_row = await self.db.ensure_account(mode, settings.trading.initial_paper_balance)
                open_positions = await self.db.get_open_positions(mode)
                pending_orders = await self.db.get_pending_orders(mode)
                daily_closes = await self._get_daily_closes(chosen_symbol) if opening else None
                source = "synthetic_demo" if demo_mode else scan.get("data_source", "unavailable")
                if opening and not demo_mode:
                    if mode != "paper":
                        source = worst_data_source(source, (sym_bundle or {}).get("data_source"))
                    try:
                        current_price = await self.market.entry_price(chosen_symbol, action)
                    except Exception as exc:
                        return await self._committee_skipped(f"执行前报价不可用，停止开仓 ({type(exc).__name__})", trigger_type)
                    if time.perf_counter() - t_convene > 120 or not self._entry_allowed(settings):
                        return await self._committee_skipped("决策已超时或控制状态发生变化", trigger_type)
                audit = self.risk.audit_decision(
                    settings=settings,
                    decision=decision,
                    account_state=acc_row,
                    equity=account_summary["equity"],
                    available_balance=account_summary["available_balance"],
                    open_positions=open_positions,
                    pending_orders=pending_orders,
                    current_price=current_price,
                    atr_1h=atr_1h,
                    macro_blackout=committee_out.get("macro_blackout"),
                    btc_guard_context=btc_guard,
                    funding_rate_pct=funding_pct,
                    symbol_cooldown_info=sym_cooldown,
                    regime_context=regime_ctx if (settings.trading.regime_filter_enabled and regime_ctx) else None,
                    data_source=source,
                    allowed_symbols=committee_out["candidate_symbols"] if action in ("OPEN_LONG", "OPEN_SHORT") else None,
                    challenger_risk_level=(committee_out.get("challenger_report") or {}).get("overall_risk_level"),
                    news_macro_regime=(committee_out.get("news_report") or {}).get("macro_regime"),
                    daily_closes=daily_closes,
                )

                if opening and audit.approved and audit.sized_order and mode != "paper":
                    audit.sized_order["quote_monotonic"] = time.monotonic()
                exec_summary = "大总管决定观望 (HOLD)" if action == "HOLD" else f"被铁血风控拦截: {audit.rejection_reason}"
                session_id = await self.db.save_committee_session(
                    {
                        "mode": mode,
                        "trigger_type": "demo_dryrun" if demo_mode else trigger_type,
                        "candidate_symbols": committee_out["candidate_symbols"],
                        "chosen_symbol": chosen_symbol,
                        "market_regime": decision.get("market_regime", "RANGING"),
                        "selected_strategy": decision.get("selected_strategy", "DEFENSIVE_HOLD"),
                        "action": action,
                        "confidence": int(decision.get("confidence", 0) or 0),
                        "chart_paths": committee_out["chart_paths"],
                        "technical_reports": committee_out["technical_reports"],
                        "derivatives_reports": committee_out["derivatives_reports"],
                        "news_report": committee_out["news_report"],
                        "challenger_report": committee_out["challenger_report"],
                        "chief_decision": decision,
                        "risk_passed": audit.approved,
                        "risk_audit": audit.to_dict(),
                        "execution_summary": exec_summary,
                        "latency_ms": committee_out["latency_ms"],
                        "models_used": committee_out["models_used"],
                        "token_usage": committee_out["token_usage"],
                    }
                )

                exec_res: dict[str, Any] | None = None
                if audit.approved and audit.sized_order:
                    if opening and not self._entry_allowed(settings):
                        return await self._committee_skipped("开仓前系统已暂停或配置变更", trigger_type)
                    if mode == "paper":
                        exec_res = await self.paper_broker.execute_order(
                            settings, audit.sized_order, current_price, decision_id=session_id
                        )
                        if audit.sized_order.get("action") == "CLOSE_POSITION" and exec_res.get("position_id"):
                            self.schedule_post_trade_review(int(exec_res["position_id"]), exec_res.get("lesson_id"))
                    else:
                        exec_res = await self.binance_broker.execute_order(
                            settings, mode, audit.sized_order, decision_id=session_id
                        )
                        if audit.sized_order.get("action") == "CLOSE_POSITION":
                            for pid, lid in zip(exec_res.get("position_ids", []), exec_res.get("lesson_ids", [])):
                                self.schedule_post_trade_review(int(pid), int(lid))
                    exec_summary = exec_res.get("summary", exec_summary)
                    # Update session execution summary
                    conn = await self.db._connect()
                    try:
                        await conn.execute(
                            "UPDATE committee_sessions SET execution_summary = ? WHERE id = ?",
                            (exec_summary, session_id),
                        )
                        await conn.commit()
                    finally:
                        await conn.close()

            if audit.approved and audit.sized_order:

                # Refresh equity snapshot immediately after fill
                if mode == "paper":
                    s_after = await self.paper_broker.get_account_summary(settings)
                    await self.db.add_equity_snapshot(
                        "paper",
                        s_after["wallet_balance"],
                        s_after["unrealized_pnl"],
                        s_after["equity"],
                        len(await self.db.get_open_positions("paper")),
                    )

                # Send trade notification
                if settings.notify.notify_on_trade:
                    so = audit.sized_order
                    color = "green" if so.get("side") == "LONG" else "red"
                    lines = [
                        f"**模式**: `{mode.upper()}` | **策略**: `{so.get('strategy', '-')}` | **行情**: `{so.get('regime', '-')}`",
                        f"**执行结果**: {exec_summary}",
                        f"**点位**: 入场 `{so.get('entry_price')}` | 止损 `{so.get('stop_loss')}` | TP1 `{so.get('tp1_price')}` | TP2 `{so.get('tp2_price')}`",
                        f"**风控核算**: 杠杆 `{so.get('leverage', 1)}x` | 盈亏比 `{so.get('rr_ratio', 0)}:1` | 最大风险 `${so.get('risk_usdt', 0)}`",
                        f"**大总管理由**: {str(decision.get('reasoning', ''))[:240]}",
                    ]
                    await self.notify.send_alert(
                        settings.notify,
                        f"AI 开单通知 | {chosen_symbol} {so.get('side', '')}",
                        lines,
                        color=color,
                    )

            live_hub.set_node(
                "risk_executor",
                "done" if audit.approved else "blocked",
                exec_summary[:95],
                detail="请以最新成交和保护单核对结果为准",
                log_level="INFO" if audit.approved else "WARN",
            )
            live_hub.set_phase("MONITORING")
            self._refresh_schedule_times()

            self._last_committee_ts = time.time()
            await self.db.log_event(
                "INFO",
                "COMMITTEE",
                f"AI 会诊 #{session_id} 完成 | 动作: {action} {chosen_symbol} | 风控: {'通过' if audit.approved else '拦截'} | {exec_summary}",
            )
            return {
                "session_id": session_id,
                "action": action,
                "chosen_symbol": chosen_symbol,
                "risk_passed": audit.approved,
                "risk_audit": audit.to_dict(),
                "execution_summary": exec_summary,
                "execution_result": exec_res,
                "chief_decision": decision,
                "chart_paths": committee_out["chart_paths"],
                "latency_ms": committee_out["latency_ms"],
            }

    async def get_performance_metrics(self) -> dict[str, Any]:
        mode = self.cfg_mgr.settings.trading.mode
        closed = await self.db.get_closed_positions(mode, limit=500)
        curve = await self.db.get_equity_curve(mode, limit=500)

        total_trades = len(closed)
        wins = [p for p in closed if (float(p["realized_pnl"]) - float(p["funding_paid"])) > 0]
        losses = [p for p in closed if (float(p["realized_pnl"]) - float(p["funding_paid"])) < 0]
        win_rate = round(len(wins) / total_trades * 100.0, 1) if total_trades > 0 else 0.0

        avg_win = sum(float(p["realized_pnl"]) - float(p["funding_paid"]) for p in wins) / len(wins) if wins else 0.0
        avg_loss = abs(sum(float(p["realized_pnl"]) - float(p["funding_paid"]) for p in losses) / len(losses)) if losses else 0.0
        profit_factor = round(
            sum(float(p["realized_pnl"]) - float(p["funding_paid"]) for p in wins)
            / max(abs(sum(float(p["realized_pnl"]) - float(p["funding_paid"]) for p in losses)), 1e-9),
            2,
        ) if losses else None
        realized_rr = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0.0

        # Max drawdown from equity curve
        max_dd = 0.0
        peak = 0.0
        for pt in curve:
            eq = float(pt["equity"])
            if eq > peak:
                peak = eq
            if peak > 0:
                dd = (peak - eq) / peak * 100.0
                if dd > max_dd:
                    max_dd = dd

        # Strategy breakdown
        by_strategy: dict[str, dict[str, Any]] = {}
        for p in closed:
            strat = p["strategy"]
            net = float(p["realized_pnl"]) - float(p["funding_paid"])
            slot = by_strategy.setdefault(strat, {"strategy": strat, "trades": 0, "wins": 0, "net_pnl": 0.0})
            slot["trades"] += 1
            if net > 0:
                slot["wins"] += 1
            slot["net_pnl"] = round(slot["net_pnl"] + net, 2)
        for slot in by_strategy.values():
            slot["win_rate"] = round(slot["wins"] / slot["trades"] * 100.0, 1) if slot["trades"] else 0.0

        total_fees = round(sum(float(p["fees_paid"]) for p in closed), 2)
        return {
            "drawdown_since": curve[0]["timestamp"] if curve else None,
            "equity_samples": len(curve),
            "trade_limit": 500,
            "total_trades": total_trades,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "realized_rr": realized_rr,
            "max_drawdown_pct": round(max_dd, 2),
            "total_fees_paid": total_fees,
            "by_strategy": list(by_strategy.values()),
        }

    async def daily_summary_job(self) -> None:
        self.cleanup_old_charts(keep_latest=200)
        try:
            await self.db.prune_old_records()
        except Exception as exc:
            logger.debug("DB retention prune warning: %s", exc)
        settings = self.cfg_mgr.settings
        if not settings.notify.notify_daily_summary:
            return
        acc = await self.get_account_summary()
        perf = await self.get_performance_metrics()
        lines = [
            f"**模式**: `{acc['mode'].upper()}`",
            f"**总权益**: `${acc['equity']:,.2f}` | **累计收益**: `{acc['total_pnl']:+.2f} USDT ({acc['total_pnl_pct']:+.2f}%)`",
            f"**今日盈亏**: `{acc['daily_pnl']:+.2f} USDT ({acc['daily_pnl_pct']:+.2f}%)`",
            f"**最近交易**: `{perf['total_trades']} 笔` | **胜率**: `{perf['win_rate']}%` | **近500个快照最大回撤**: `{perf['max_drawdown_pct']}%`",
        ]
        await self.notify.send_alert(settings.notify, "AI 量化每日战报", lines, color="blue")


engine = TradingEngine()
