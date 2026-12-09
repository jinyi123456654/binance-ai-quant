"""Master trading engine orchestrating scheduled radar scans, AI committee sessions, ticks, and stats."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend.agents.committee import TradingCommittee
from backend.agents.llm_client import LLMCallError
from backend.config import ConfigManager, config_manager
from backend.database import Database, db
from backend.live_state import live_hub
from backend.market.binance_data import BinanceMarketClient, market_client
from backend.market.news_macro import NewsMacroService, news_macro_service
from backend.market.screener import Top30Screener
from backend.notify.notifier import Notifier, notifier
from backend.trading.binance_broker import BinanceFuturesBroker
from backend.trading.paper_broker import PaperBroker
from backend.trading.risk_engine import RiskEngine, risk_engine

logger = logging.getLogger(__name__)


class TradingEngine:
    """Coordinates Top-30 screening, 5-agent AI committee, deterministic risk checks, brokers, and scheduler."""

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
        self.paper_broker = PaperBroker(database)
        self.binance_broker = BinanceFuturesBroker(database)
        self.scheduler = AsyncIOScheduler(timezone="UTC")
        self._committee_lock = asyncio.Lock()
        self._last_committee_ts: float = 0.0
        self._last_snapshot_ts: float = 0.0
        self._started = False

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
        self.scheduler.start()
        self._started = True
        self.sync_agent_models()
        self._refresh_schedule_times()
        live_hub.emit("risk_executor", f"引擎启动完成（{settings.trading.mode.upper()}），进入 24/7 自动巡航守护")
        await self.db.log_event("INFO", "SYSTEM", "量化引擎启动完成，进入 24/7 自动监控状态")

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

    async def tick_positions(self) -> list[dict[str, Any]]:
        """Update mark prices and enforce SL / TP1(+breakeven) / TP2 / limit fills across paper, demo, and live modes."""
        settings = self.cfg_mgr.settings
        mode = settings.trading.mode
        events: list[dict[str, Any]] = []

        if mode == "paper":
            open_pos = await self.db.get_open_positions("paper")
            pending = await self.db.get_pending_orders("paper")
            symbols = list({p["symbol"] for p in open_pos} | {o["symbol"] for o in pending})
            if symbols:
                prices = await self.market.get_mark_prices(symbols)
                events = await self.paper_broker.process_market_ticks(settings, prices)
        else:
            try:
                events = await self.binance_broker.sync_exchange_state(settings, mode)
            except Exception as exc:
                logger.warning("Exchange state sync error (%s): %s", mode, exc)

        for ev in events:
            live_hub.emit("risk_executor", ev["message"], level="INFO")
            await self.db.log_event("INFO", "EXECUTION", ev["message"], ev)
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
        try:
            await self.run_committee_cycle(trigger_type="scheduled_1h")
        except Exception as exc:
            logger.exception("Scheduled committee job error: %s", exc)
            await self.db.log_event("ERROR", "COMMITTEE", f"AI 投委会定时巡检异常: {exc}")

    async def run_committee_cycle(
        self,
        trigger_type: str = "manual",
        demo_mode: bool = False,
        precomputed_scan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full pipeline: L1 Radar -> 5-Agent Vision Committee -> Hard Risk Audit -> Broker Execution -> Notify."""
        async with self._committee_lock:
            settings = self.cfg_mgr.settings
            mode = settings.trading.mode
            if demo_mode and mode != "paper":
                raise RuntimeError("实盘/测试网模式下禁止执行演示演练。")
            scan = precomputed_scan or await self.run_radar_scan()
            btc_context = {
                "btc_price": scan["btc_price"],
                "btc_change_24h_pct": scan["btc_change_24h"],
                "market_source": scan.get("data_source", "binance_fapi"),
            }
            account_summary = await self.get_account_summary()
            open_positions = await self.db.get_open_positions(mode)
            pending_orders = await self.db.get_pending_orders(mode)
            recent_lessons = await self.db.get_recent_lessons(mode, limit=10)

            try:
                committee_out = await self.committee.convene(
                    settings=settings,
                    candidates=scan["top_candidates"],
                    btc_context=btc_context,
                    account_summary=account_summary,
                    open_positions=open_positions,
                    pending_orders=pending_orders,
                    recent_lessons=recent_lessons,
                    demo_mode=demo_mode,
                )
            except LLMCallError as exc:
                await self.db.log_event("ERROR", "LLM", str(exc))
                raise

            decision = committee_out["chief_decision"]
            chosen_symbol = str(decision.get("symbol", "")).upper().strip()
            action = str(decision.get("action", "HOLD")).upper().strip()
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
                f"硬风控官正在审查 {action} {chosen_symbol}（以损定仓 + 12 条风控红线）...",
                model="Deterministic Guard",
                log_level="INFO",
            )
            acc_row = await self.db.ensure_account(mode, settings.trading.initial_paper_balance)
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
            )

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
                if mode == "paper":
                    exec_res = await self.paper_broker.execute_order(
                        settings, audit.sized_order, current_price, decision_id=session_id
                    )
                else:
                    exec_res = await self.binance_broker.execute_order(
                        settings, mode, audit.sized_order, decision_id=session_id
                    )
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
                detail="20s 实时盯盘守护中 · 硬止损/TP1移保本已武装",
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
        ) if losses else (round(avg_win, 2) if wins else 0.0)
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
        settings = self.cfg_mgr.settings
        if not settings.notify.notify_daily_summary:
            return
        acc = await self.get_account_summary()
        perf = await self.get_performance_metrics()
        lines = [
            f"**模式**: `{acc['mode'].upper()}`",
            f"**总权益**: `${acc['equity']:,.2f}` | **累计收益**: `{acc['total_pnl']:+.2f} USDT ({acc['total_pnl_pct']:+.2f}%)`",
            f"**今日盈亏**: `{acc['daily_pnl']:+.2f} USDT ({acc['daily_pnl_pct']:+.2f}%)`",
            f"**历史交易**: `{perf['total_trades']} 笔` | **胜率**: `{perf['win_rate']}%` | **最大回撤**: `{perf['max_drawdown_pct']}%`",
        ]
        await self.notify.send_alert(settings.notify, "AI 量化每日战报", lines, color="blue")


engine = TradingEngine()
