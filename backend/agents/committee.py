"""5-Agent AI Committee orchestrator (Parallel Analysts -> Risk Challenger -> Chief Trader)."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.agents.llm_client import LLMCallError, UnifiedLLMClient, llm_client
from backend.agents.schemas import (
    ChallengerReportSchema,
    ChiefDecisionSchema,
    DerivativesReportSchema,
    NewsReportSchema,
    TechnicalReportSchema,
)
from backend.agents.prompts import (
    CHIEF_TRADER_SYSTEM,
    DERIVATIVES_FLOW_SYSTEM,
    NEWS_MACRO_SYSTEM,
    RISK_CHALLENGER_SYSTEM,
    TECHNICAL_TEXT_ONLY_SYSTEM,
    TECHNICAL_VISION_SYSTEM,
    build_challenger_user_prompt,
    build_chief_user_prompt,
    build_derivatives_user_prompt,
    build_news_user_prompt,
    build_technical_user_prompt,
)
from backend.config import AppSettings
from backend.live_state import live_hub
from backend.market.binance_data import BinanceMarketClient, worst_data_source
from backend.market.chart_gen import render_dual_kline_chart
from backend.market.indicators import _smart_round, summarize_timeframe
from backend.market.news_macro import NewsMacroService

logger = logging.getLogger(__name__)


# Vision-degraded downgrade caps (P1): a text-only technical report may still
# inform, but cannot carry full-strength scores/confidence into an entry.
VISION_DEGRADED_TECH_SCORE_CAP = 65
VISION_DEGRADED_CONFIDENCE_CAP = 74


def _is_degraded(report: Any) -> bool:
    return isinstance(report, dict) and bool(report.get("degraded") or report.get("parse_error"))


def enforce_veto_defaults(news_report: dict[str, Any], challenger_report: dict[str, Any]) -> list[str]:
    """P0-3: consume degraded/parse_error flags on veto-role agents.

    A degraded challenger is forced to EXTREME and degraded news to HIGH_RISK
    (even if a fake/partial payload claims otherwise), so both the Chief prompt
    and RiskEngine's code-level veto see the fail-closed verdict. Returns the
    list of degraded veto roles.
    """
    degraded: list[str] = []
    if _is_degraded(challenger_report):
        challenger_report["overall_risk_level"] = "EXTREME"
        degraded.append("risk_challenger")
    if _is_degraded(news_report):
        news_report["macro_regime"] = "HIGH_RISK"
        degraded.append("news_macro")
    return degraded


def collect_degraded_roles(
    tech_reports: dict[str, Any],
    deriv_reports: dict[str, Any],
    news_report: dict[str, Any],
    challenger_report: dict[str, Any],
    chief_decision: dict[str, Any] | None = None,
) -> list[str]:
    roles: list[str] = []
    if any(_is_degraded(r) for r in (tech_reports or {}).values()):
        roles.append("technical_vision")
    if any(_is_degraded(r) for r in (deriv_reports or {}).values()):
        roles.append("derivatives_flow")
    roles.extend(enforce_veto_defaults(news_report, challenger_report))
    if chief_decision is not None and _is_degraded(chief_decision):
        roles.append("chief_trader")
    return roles


def apply_degraded_veto(
    chief_decision: dict[str, Any], degraded_roles: list[str]
) -> tuple[dict[str, Any], bool]:
    """Block entries when any agent degraded; CLOSE_POSITION (risk-reducing) stays allowed."""
    if not degraded_roles:
        return chief_decision, False
    action = str(chief_decision.get("action", "HOLD")).upper().strip()
    decision = dict(chief_decision)
    decision["degraded_roles"] = list(degraded_roles)
    decision["veto_blocked"] = action in ("OPEN_LONG", "OPEN_SHORT")
    if decision["veto_blocked"]:
        decision["action"] = "HOLD"
        decision["confidence"] = 0
        decision["reasoning"] = (
            f"[fail-closed 否决] 智能体降级/解析失败 ({', '.join(degraded_roles)})，禁止开仓强制观望 HOLD。"
            + str(decision.get("reasoning", ""))
        )
    return decision, bool(decision["veto_blocked"])


def build_gate_attribution(
    chief_decision: dict[str, Any],
    tech_reports: dict[str, Any],
    deriv_reports: dict[str, Any],
    news_report: dict[str, Any],
    challenger_report: dict[str, Any],
    degraded_roles: list[str],
    veto_blocked: bool,
    precise_levels: dict[str, Any] | None = None,
    min_rr_ratio: float | None = None,
) -> dict[str, Any]:
    """Deterministic per-session gate attribution (observability only).

    HOLD sessions previously showed only 'risk passed' (RiskEngine approves
    HOLD trivially), so nobody could tell whether a hard veto, a degraded
    agent, or the chief's own discretion blocked entry. This records which
    gate was actually binding, cross-checking the chief's self-reported
    hold_reason_code against code-level veto state. Changes no thresholds.
    """
    action = str(chief_decision.get("action", "HOLD")).upper().strip()
    news_regime = str((news_report or {}).get("macro_regime", "")).upper().strip()
    challenger_level = str((challenger_report or {}).get("overall_risk_level", "")).upper().strip()
    hard_veto = bool(
        degraded_roles
        or news_regime in ("HIGH_RISK", "BLACKOUT")
        or challenger_level == "EXTREME"
    )
    if action in ("OPEN_LONG", "OPEN_SHORT"):
        primary = "NONE_ENTRY_ATTEMPTED"
    elif veto_blocked or degraded_roles:
        primary = "DEGRADED_FAIL_CLOSED"
    elif news_regime in ("HIGH_RISK", "BLACKOUT"):
        primary = "NEWS_HIGH_RISK_VETO"
    elif challenger_level == "EXTREME":
        primary = "CHALLENGER_EXTREME_VETO"
    elif str(chief_decision.get("hold_reason_code") or "").strip():
        primary = f"CHIEF_{str(chief_decision['hold_reason_code']).upper().strip()}"
    else:
        primary = "CHIEF_DISCRETIONARY_HOLD"

    def _bias_counts(reports: dict[str, Any], key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in (reports or {}).values():
            if isinstance(r, dict):
                b = str(r.get(key, "NEUTRAL")).upper().strip() or "NEUTRAL"
                counts[b] = counts.get(b, 0) + 1
        return counts

    tech_scores = [
        int(r["tech_score"])
        for r in (tech_reports or {}).values()
        if isinstance(r, dict) and isinstance(r.get("tech_score"), (int, float))
    ]
    squeeze_syms = [
        sym
        for sym, lv in (precise_levels or {}).items()
        if isinstance(lv, dict) and lv.get("squeeze_on") and not lv.get("squeeze_release")
    ]
    try:
        confidence = int(chief_decision.get("confidence") or 0)
    except (TypeError, ValueError):
        confidence = 0
    return {
        "primary_blocker": primary,
        "hard_veto_present": hard_veto,
        "action": action,
        "news_macro_regime": news_regime or None,
        "challenger_risk_level": challenger_level or None,
        "degraded_roles": list(degraded_roles),
        "veto_blocked": bool(veto_blocked),
        "chief_hold_reason_code": str(chief_decision.get("hold_reason_code") or "") or None,
        "chief_confidence": confidence,
        "chief_market_regime": chief_decision.get("market_regime"),
        "selected_strategy": chief_decision.get("selected_strategy"),
        "tech_bias_counts": _bias_counts(tech_reports, "bias"),
        "max_tech_score": max(tech_scores) if tech_scores else None,
        "flow_bias_counts": _bias_counts(deriv_reports, "flow_bias"),
        "squeeze_unresolved_symbols": squeeze_syms,
        "min_rr_ratio": min_rr_ratio,
    }


class TradingCommittee:
    """Runs the 5-agent multi-disciplinary investment committee for shortlisted candidates."""

    def __init__(
        self,
        market: BinanceMarketClient,
        news_service: NewsMacroService,
        client: UnifiedLLMClient = llm_client,
    ) -> None:
        self.market = market
        self.news_service = news_service
        self.client = client

    async def convene(
        self,
        settings: AppSettings,
        candidates: list[dict[str, Any]],
        btc_context: dict[str, Any],
        account_summary: dict[str, Any],
        open_positions: list[dict[str, Any]],
        pending_orders: list[dict[str, Any]],
        recent_lessons: list[dict[str, Any]],
        demo_mode: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        llm_cfg = settings.llm

        if not demo_mode:
            # P1: actually run model validation (cached per config in the client).
            # Failure raises loudly here instead of silently switching models later.
            # Hook: engine owner should also call client.ensure_models_validated()
            # at startup so guardian/review are covered before first committee.
            await self.client.ensure_models_validated(llm_cfg)

        # Limit deep analysis to top 3 candidates + any open positions not already in list (max 4 total)
        open_pos_map = {p["symbol"]: p for p in open_positions}
        selected_items: list[dict[str, Any]] = list(candidates[:3])
        selected_syms = {c["symbol"] for c in selected_items}
        for pos in open_positions:
            if pos["symbol"] not in selected_syms and len(selected_items) < 4:
                selected_items.append(
                    {
                        "symbol": pos["symbol"],
                        "base": pos["symbol"].replace("USDT", ""),
                        "rank": 0,
                        "price": pos["mark_price"],
                        "change_24h_pct": 0.0,
                        "market_cap": 0.0,
                        "fdv": 0.0,
                        "circulating_ratio": 1.0,
                        "quote_volume_24h": 0.0,
                        "turnover_24h_pct": 0.0,
                    }
                )
                selected_syms.add(pos["symbol"])

        symbols = [c["symbol"] for c in selected_items]
        bases = [c.get("base") or c["symbol"].replace("USDT", "") for c in selected_items]
        sym_str = " / ".join(bases)

        live_hub.set_phase("COMMITTEE", active_symbols=symbols)
        live_hub.set_node(
            "technical_vision",
            "working",
            f"正在拉取多周期 K 线并渲染 {sym_str} 4H+1H 视觉图...",
            model=llm_cfg.routes["technical_vision"].model,
            log_level="INFO",
        )
        live_hub.set_node(
            "derivatives_flow",
            "working",
            f"正在采集 {sym_str} 资金费率、OI 持仓与多空比...",
            model=llm_cfg.routes["derivatives_flow"].model,
        )
        live_hub.set_node(
            "news_macro",
            "working",
            f"正在抓取加密快讯并匹配 {sym_str} 与宏观日历...",
            model=llm_cfg.routes["news_macro"].model,
        )
        live_hub.set_node("risk_challenger", "idle", "排队中 · 等待前三路分析师提交报告", model=llm_cfg.routes["risk_challenger"].model)
        live_hub.set_node("chief_trader", "idle", "排队中 · 等待完整投委会材料", detail="", duration_ms=0,
                          model=llm_cfg.routes["chief_trader"].model)

        # Step 1: Collect multi-timeframe OHLCV, derivatives, dual K-line charts, and news concurrently
        async def prep_symbol(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            sym = item["symbol"]
            df_4h, df_1h, df_15m, deriv = await asyncio.gather(
                self.market.get_klines(sym, "4h", 120),
                self.market.get_klines(sym, "1h", 240),
                self.market.get_klines(sym, "15m", 240),
                self.market.get_derivatives_metrics(sym),
            )
            tf_4h = summarize_timeframe(df_4h, "4h")
            tf_1h = summarize_timeframe(df_1h, "1h")
            tf_15m = summarize_timeframe(df_15m, "15m")

            deriv_enriched = dict(deriv)
            deriv_enriched.setdefault("taker_buy_pct_15m", tf_15m.get("taker_buy_pct"))
            deriv_enriched.setdefault("taker_buy_pct_1h", tf_1h.get("taker_buy_pct"))
            deriv_enriched.setdefault("cvd_48_15m", tf_15m.get("cvd_48"))
            deriv_enriched.setdefault("cvd_48_1h", tf_1h.get("cvd_48"))
            deriv_enriched.setdefault("cvd_div_15m", tf_15m.get("cvd_div"))
            deriv_enriched.setdefault("cvd_div_1h", tf_1h.get("cvd_div"))
            deriv_enriched.setdefault("price_change_4h_pct", item.get("change_4h_pct"))

            chart_meta = {
                "change_pct": item.get("change_24h_pct", 0.0),
                "funding_rate_pct": deriv_enriched.get("funding_rate_pct"),
                "regime": tf_1h.get("regime"),
                "ker14": tf_1h.get("ker14"),
                "chop14": tf_1h.get("chop14"),
                "squeeze_on": tf_1h.get("squeeze_on"),
                "squeeze_release": tf_1h.get("squeeze_release"),
                "bb_width_pctile": tf_1h.get("bb_width_pctile"),
                "cvd_div": tf_15m.get("cvd_div") or tf_1h.get("cvd_div"),
                "sfp_signal": tf_15m.get("sfp_signal") or tf_1h.get("sfp_signal"),
            }
            chart_info = await asyncio.to_thread(
                render_dual_kline_chart,
                sym,
                df_4h,
                df_1h,
                chart_meta,
                open_pos_map.get(sym),
            )
            return sym, {
                "radar": item,
                "data_source": worst_data_source(
                    df_4h.attrs.get("data_source"), df_1h.attrs.get("data_source"),
                    df_15m.attrs.get("data_source"), deriv.get("source"),
                ),
                "tf_4h": tf_4h,
                "tf_1h": tf_1h,
                "tf_15m": tf_15m,
                "derivatives": deriv_enriched,
                "chart": chart_info,
            }

        prep_results, news_bundle = await asyncio.gather(
            asyncio.gather(*(prep_symbol(item) for item in selected_items)),
            self.news_service.fetch_news(
                target_bases=bases,
                cryptopanic_key=settings.trading.cryptopanic_api_key,
                blackout_window_minutes=settings.risk.macro_blackout_minutes,
            ),
        )
        sym_bundles: dict[str, dict[str, Any]] = dict(prep_results)
        chart_paths = {sym: b["chart"]["web_url"] for sym, b in sym_bundles.items()}

        if demo_mode:
            return self._synthesize_demo_session(
                symbols=symbols,
                sym_bundles=sym_bundles,
                news_bundle=news_bundle,
                chart_paths=chart_paths,
                t0=t0,
            )

        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        models_used: dict[str, str] = {}

        def _acc_usage(role: str, res: dict[str, Any]) -> None:
            models_used[role] = f"{res['provider']}/{res['model']}"
            if res.get("resolved_model") and res["resolved_model"] != res["model"]:
                models_used[role + "_resolved"] = str(res["resolved_model"])
            u = res.get("usage", {})
            for k in total_usage:
                total_usage[k] += int(u.get(k, 0))

        # Step 2: Run Agents 1 (Vision Technical), 2 (Derivatives/Flow), 3 (News/Macro) in parallel
        tech_route = llm_cfg.routes["technical_vision"]
        deriv_route = llm_cfg.routes["derivatives_flow"]
        news_route = llm_cfg.routes["news_macro"]
        challenger_route = llm_cfg.routes["risk_challenger"]
        chief_route = llm_cfg.routes["chief_trader"]

        tech_inputs: dict[str, dict[str, Any]] = {}

        async def run_tech_all() -> dict[str, Any]:
            t_s = time.perf_counter()
            live_hub.set_node(
                "technical_vision",
                "working",
                f"正在分析 {sym_str} 多周期形态与支撑压力位...",
                model=tech_route.model,
            )
            results: dict[str, Any] = {}
            used_m = tech_route.model

            async def _one_tech(sym: str) -> tuple[str, dict[str, Any], str]:
                b = sym_bundles[sym]
                live_hub.emit("technical_vision", f"正在分析 {sym}（现价 {b['tf_1h']['price']}）")
                prompt = build_technical_user_prompt(
                    sym, b["tf_4h"], b["tf_1h"], b["tf_15m"], has_image=llm_cfg.vision_enabled
                )
                res = await self.client.call_json(
                    llm_cfg,
                    tech_route,
                    TECHNICAL_VISION_SYSTEM if llm_cfg.vision_enabled else TECHNICAL_TEXT_ONLY_SYSTEM,
                    prompt,
                    image_b64=b["chart"]["base64_png"] if llm_cfg.vision_enabled else None,
                    response_schema=TechnicalReportSchema,
                    role="technical_vision",
                    expected_symbol=sym,
                    daily_token_budget=settings.trading.daily_token_budget,
                )
                _acc_usage("technical_vision", res)
                rep = dict(res["data"])
                retry_reason = res.get("technical_retry_reason")
                if _is_degraded(rep):
                    live_hub.emit("technical_vision", f"{sym} 技术报告不可用，禁止开仓 · {rep.get('validation_error')}", level="ERROR")
                elif retry_reason:
                    live_hub.emit("technical_vision", f"{sym} 首次{retry_reason}，重试校验通过", level="INFO")
                tech_inputs[sym] = {
                    "model_used": f"{res['provider']}/{res['model']}",
                    "image_sent": res.get("image_sent", False),
                    "retry_reason": retry_reason or "",
                }
                if res.get("vision_degraded") and not _is_degraded(rep):
                    rep["vision_degraded"] = True
                    rep["decision_note"] = "无图决策(视觉模型降级为纯文本)"
                    # P1 downgrade: no-chart report cannot carry full-strength score.
                    try:
                        rep["tech_score"] = min(int(rep.get("tech_score", 50)), VISION_DEGRADED_TECH_SCORE_CAP)
                    except (TypeError, ValueError):
                        rep["tech_score"] = 50
                return sym, rep, f"{res['provider']}/{res['model']}"

            # Per-symbol calls are independent: run concurrently (was serial,
            # up to 4 sequential vision calls on the critical path).
            for sym, rep, used_m in await asyncio.gather(*(_one_tech(sym) for sym in symbols)):
                results[sym] = rep
            failed = [s for s, report in results.items() if _is_degraded(report)]
            top_line = " | ".join(
                f"{s}:无有效报告" if _is_degraded(r) else f"{s}:{r.get('bias','--')}({r.get('tech_score','-')})"
                for s, r in results.items()
            )
            live_hub.set_node(
                "technical_vision",
                "error" if failed else "done",
                f"{len(failed)} 份技术报告不可用，禁止开仓" if failed else "多周期技术与点位研判完成",
                detail=top_line,
                model=used_m,
                duration_ms=int((time.perf_counter() - t_s) * 1000),
                log_level="ERROR" if failed else "INFO",
            )
            return results

        async def run_deriv_all() -> dict[str, Any]:
            t_s = time.perf_counter()
            live_hub.set_node(
                "derivatives_flow",
                "working",
                f"正在分析 {sym_str} 资金费率拥挤度与 OI 异动...",
                model=deriv_route.model,
            )
            results: dict[str, Any] = {}
            used_m = deriv_route.model

            async def _one_deriv(sym: str) -> tuple[str, dict[str, Any], str]:
                b = sym_bundles[sym]
                prompt = build_derivatives_user_prompt(sym, b["radar"], b["derivatives"], btc_context)
                res = await self.client.call_json(
                    llm_cfg,
                    deriv_route,
                    DERIVATIVES_FLOW_SYSTEM,
                    prompt,
                    response_schema=DerivativesReportSchema,
                    role="derivatives_flow",
                    daily_token_budget=settings.trading.daily_token_budget,
                )
                _acc_usage("derivatives_flow", res)
                return sym, res["data"], f"{res['provider']}/{res['model']}"

            for sym, data, used_m in await asyncio.gather(*(_one_deriv(sym) for sym in symbols)):
                results[sym] = data
            top_line = " | ".join(f"{s.replace('USDT','')}:{r.get('flow_bias','--')}({r.get('crowding_risk','-')})" for s, r in results.items())
            live_hub.set_node(
                "derivatives_flow",
                "done",
                "合约资金与流通面研判完成",
                detail=top_line,
                model=used_m,
                duration_ms=int((time.perf_counter() - t_s) * 1000),
                log_level="INFO",
            )
            return results

        async def run_news() -> dict[str, Any]:
            t_s = time.perf_counter()
            live_hub.set_node(
                "news_macro",
                "working",
                f"正在研判 {news_bundle.get('total_headlines', 0)} 条加密新闻与宏观情绪...",
                model=news_route.model,
            )
            prompt = build_news_user_prompt(symbols, news_bundle, btc_context)
            res = await self.client.call_json(
                llm_cfg,
                news_route,
                NEWS_MACRO_SYSTEM,
                prompt,
                response_schema=NewsReportSchema,
                role="news_macro",
                daily_token_budget=settings.trading.daily_token_budget,
            )
            _acc_usage("news_macro", res)
            data = res["data"]
            live_hub.set_node(
                "news_macro",
                "done",
                "外部新闻与宏观情绪研判完成",
                detail=f"宏观 {data.get('macro_regime', '--')} | 情绪分 {data.get('sentiment_score', 0)}",
                model=f"{res['provider']}/{res['model']}",
                duration_ms=int((time.perf_counter() - t_s) * 1000),
                log_level="INFO",
            )
            return data

        try:
            tech_reports, deriv_reports, news_report = await asyncio.gather(
                run_tech_all(),
                run_deriv_all(),
                run_news(),
            )

            # Step 3: Agent 4 — Risk Challenger (Devil's Advocate)
            t_c = time.perf_counter()
            live_hub.set_node(
                "risk_challenger",
                "working",
                "魔鬼代言人正在挑刺：排查假突破、BTC 联动与诱多隐患...",
                model=challenger_route.model,
                log_level="INFO",
            )
            challenger_prompt = build_challenger_user_prompt(
                tech_reports, deriv_reports, news_report, btc_context, open_positions
            )
            challenger_res = await self.client.call_json(
                llm_cfg,
                challenger_route,
                RISK_CHALLENGER_SYSTEM,
                challenger_prompt,
                response_schema=ChallengerReportSchema,
                role="risk_challenger",
                daily_token_budget=settings.trading.daily_token_budget,
            )
            _acc_usage("risk_challenger", challenger_res)
            challenger_report = challenger_res["data"]
            live_hub.set_node(
                "risk_challenger",
                "done",
                "风险挑刺与反方审视完成",
                detail=f"风险评级: {challenger_report.get('overall_risk_level', '--')} | {str(challenger_report.get('recommended_caution', ''))[:60]}",
                model=f"{challenger_res['provider']}/{challenger_res['model']}",
                duration_ms=int((time.perf_counter() - t_c) * 1000),
                log_level="INFO",
            )

            # P0-3: consume degraded flags BEFORE the Chief sees the reports --
            # degraded challenger/news are forced to EXTREME/HIGH_RISK vetoes.
            _veto_degraded = enforce_veto_defaults(news_report, challenger_report)
            if _veto_degraded:
                logger.error(
                    "VETO AGENT DEGRADED %s -- forcing fail-closed veto (challenger=%s news=%s), entries blocked",
                    _veto_degraded,
                    challenger_report.get("overall_risk_level"),
                    news_report.get("macro_regime"),
                )
                live_hub.emit(
                    "risk_challenger",
                    f"否决智能体降级 {_veto_degraded}，fail-closed 禁止开仓",
                    level="ERROR",
                )

            # Step 4: Agent 5 — Chief Trader / Portfolio Manager
            t_chief = time.perf_counter()
            chief_mode = llm_cfg.chief_speed_for(chief_route)
            speed_label = {"default": "原模式", "balanced": "均衡", "fast": "快速"}[chief_mode]
            deadline = t0 + settings.trading.committee_timeout_seconds

            def report_attempt(target: str, kind: str, seconds: float) -> None:
                now = time.perf_counter()
                label = speed_label if target.startswith("deepseek/") else "默认"
                live_hub.set_node(
                    "chief_trader", "working",
                    f"大总管 · {label} · {kind} {target}",
                    detail=f"本次最多 {seconds:.1f}s · 发起时全轮剩余 {max(0.0, deadline-now):.1f}s",
                    model=target, duration_ms=int((now - t_chief) * 1000), log_level="INFO",
                )

            precise_levels = {
                sym: {
                    "current_price": b["tf_1h"]["price"],
                    "regime": b["tf_1h"].get("regime"),
                    "regime_15m": b["tf_15m"].get("regime"),
                    "ker14": b["tf_1h"].get("ker14"),
                    "chop14": b["tf_1h"].get("chop14"),
                    "ker14_15m": b["tf_15m"].get("ker14"),
                    "chop14_15m": b["tf_15m"].get("chop14"),
                    "squeeze_on": bool(b["tf_15m"].get("squeeze_on") or b["tf_1h"].get("squeeze_on")),
                    "squeeze_release": bool(b["tf_15m"].get("squeeze_release") or b["tf_1h"].get("squeeze_release")),
                    "squeeze_on_15m": b["tf_15m"].get("squeeze_on"),
                    "squeeze_release_15m": b["tf_15m"].get("squeeze_release"),
                    "squeeze_on_1h": b["tf_1h"].get("squeeze_on"),
                    "squeeze_release_1h": b["tf_1h"].get("squeeze_release"),
                    "bb_width_pctile": b["tf_1h"].get("bb_width_pctile"),
                    "bb_width_pctile_15m": b["tf_15m"].get("bb_width_pctile"),
                    "cvd_div": b["tf_15m"].get("cvd_div"),
                    "cvd_div_1h": b["tf_1h"].get("cvd_div"),
                    "cvd_48_15m": b["tf_15m"].get("cvd_48"),
                    "taker_buy_pct_15m": b["tf_15m"].get("taker_buy_pct"),
                    "sfp_signal": b["tf_15m"].get("sfp_signal"),
                    "sfp_signal_1h": b["tf_1h"].get("sfp_signal"),
                    "atr_1h": b["tf_1h"]["atr14"],
                    "atr_1h_pct": b["tf_1h"]["atr_pct"],
                    "atr_15m": b["tf_15m"]["atr14"],
                    "atr_15m_pct": b["tf_15m"]["atr_pct"],
                    "rsi_15m": b["tf_15m"]["rsi14"],
                    "ema_15m": b["tf_15m"]["ema_alignment"],
                    "supports_15m": b["tf_15m"]["supports"],
                    "resistances_15m": b["tf_15m"]["resistances"],
                    "supports_1h": b["tf_1h"]["supports"],
                    "resistances_1h": b["tf_1h"]["resistances"],
                    "supports_4h": b["tf_4h"]["supports"],
                    "resistances_4h": b["tf_4h"]["resistances"],
                    "funding_rate_pct": b["derivatives"].get("funding_rate_pct"),
                    "oi_change_4h_pct": b["derivatives"].get("oi_change_4h_pct"),
                }
                for sym, b in sym_bundles.items()
            }
            # 4.10 Expire post-trade lessons older than 14 days so stale single-trade hindsight doesn't pollute prompts
            lesson_cutoff = datetime.now(timezone.utc) - timedelta(days=14)
            filtered_lessons = []
            for l in recent_lessons:
                try:
                    l_dt = datetime.fromisoformat(str(l.get("created_at") or ""))
                    if l_dt.tzinfo is None:
                        l_dt = l_dt.replace(tzinfo=timezone.utc)
                    if l_dt < lesson_cutoff:
                        continue
                except Exception:
                    pass
                filtered_lessons.append(l)

            chief_prompt = build_chief_user_prompt(
                candidates_market_data=precise_levels,
                tech_reports=tech_reports,
                deriv_reports=deriv_reports,
                news_report=news_report,
                challenger_report=challenger_report,
                account_summary=account_summary,
                open_positions=open_positions,
                pending_orders=pending_orders,
                recent_lessons=filtered_lessons,
                risk_rules=settings.risk.model_dump(),
                ai_aggression=settings.trading.ai_aggression,
                compact=chief_mode != "default",
            )
            chief_res = await self.client.call_json(
                llm_cfg,
                chief_route,
                CHIEF_TRADER_SYSTEM,
                chief_prompt,
                response_schema=ChiefDecisionSchema,
                role="chief_trader",
                daily_token_budget=settings.trading.daily_token_budget,
                committee_deadline=deadline,
                on_attempt=report_attempt,
            )
            _acc_usage("chief_trader", chief_res)
            chief_decision = dict(chief_res["data"])
            chief_decision["decision_source"] = "committee"  # RiskEngine confidence-gate path marker

            # P1 vision downgrade: cap entry confidence when the chosen symbol's
            # technical report was produced without the chart.
            _chosen_sym = str(chief_decision.get("symbol", "")).upper().strip()
            _chosen_tech = tech_reports.get(_chosen_sym) or {}
            if _chosen_tech.get("vision_degraded") and str(chief_decision.get("action", "")).upper() in (
                "OPEN_LONG",
                "OPEN_SHORT",
            ):
                try:
                    _conf = int(chief_decision.get("confidence") or 0)
                except (TypeError, ValueError):
                    _conf = 0
                if _conf > VISION_DEGRADED_CONFIDENCE_CAP:
                    chief_decision["confidence"] = VISION_DEGRADED_CONFIDENCE_CAP
                    chief_decision["vision_degraded_confidence_capped"] = True
                    logger.warning(
                        "VISION DEGRADED confidence cap: %s %d -> %d",
                        _chosen_sym, _conf, VISION_DEGRADED_CONFIDENCE_CAP,
                    )

            # P0-3: any degraded agent blocks entry (structured log + live alert
            # + flags on the decision object for engine/notifier hooks).
            degraded_roles = collect_degraded_roles(
                tech_reports, deriv_reports, news_report, challenger_report, chief_decision
            )
            chief_decision, veto_blocked = apply_degraded_veto(chief_decision, degraded_roles)
            gate_attribution = build_gate_attribution(
                chief_decision,
                tech_reports,
                deriv_reports,
                news_report,
                challenger_report,
                degraded_roles,
                veto_blocked,
                precise_levels=precise_levels,
                min_rr_ratio=float(settings.risk.min_rr_ratio),
            )
            chief_decision["gate_attribution"] = gate_attribution
            logger.info(
                "GATE_ATTRIBUTION primary_blocker=%s hard_veto=%s action=%s news=%s challenger=%s "
                "degraded=%s confidence=%s regime=%s squeeze_unresolved=%s",
                gate_attribution["primary_blocker"],
                gate_attribution["hard_veto_present"],
                gate_attribution["action"],
                gate_attribution["news_macro_regime"],
                gate_attribution["challenger_risk_level"],
                gate_attribution["degraded_roles"],
                gate_attribution["chief_confidence"],
                gate_attribution["chief_market_regime"],
                gate_attribution["squeeze_unresolved_symbols"],
            )
            if degraded_roles:
                logger.error(
                    "DEGRADED AGENTS %s veto_blocked=%s action=%s symbol=%s",
                    degraded_roles, veto_blocked,
                    chief_decision.get("action"), chief_decision.get("symbol"),
                )
                live_hub.emit(
                    "chief_trader",
                    f"智能体降级 {degraded_roles}，{'已否决开仓转 HOLD' if veto_blocked else '本轮禁止开仓'}",
                    level="ERROR",
                )
            live_hub.set_node(
                "chief_trader",
                "done",
                f"最终决议: {chief_decision.get('action', 'HOLD')} {chief_decision.get('symbol', '')}".strip(),
                detail=f"行情 {chief_decision.get('market_regime', '--')} · 策略 {chief_decision.get('selected_strategy', '--')} · 信心 {chief_decision.get('confidence', 0)}/100",
                model=f"{chief_res['provider']}/{chief_res['model']}",
                duration_ms=int((time.perf_counter() - t_chief) * 1000),
                log_level="INFO",
            )
        except Exception as exc:
            for nid in ("technical_vision", "derivatives_flow", "news_macro", "risk_challenger", "chief_trader"):
                if live_hub.nodes[nid]["status"] == "working":
                    live_hub.set_node(nid, "error", f"调用异常: {str(exc)[:100]}", log_level="ERROR")
            live_hub.set_phase("MONITORING")
            raise

        # Attach display metadata only after all downstream model calls are done.
        for sym, report in tech_reports.items():
            report.update(tech_inputs.get(sym, {}))
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "candidate_symbols": symbols,
            "chart_paths": chart_paths,
            "technical_reports": tech_reports,
            "derivatives_reports": deriv_reports,
            "news_report": news_report,
            "challenger_report": challenger_report,
            "chief_decision": chief_decision,
            "sym_bundles": sym_bundles,
            "macro_blackout": news_bundle.get("macro_blackout", {"active": False}),
            "models_used": models_used,
            "token_usage": total_usage,
            "latency_ms": latency_ms,
            "degraded_roles": degraded_roles,
            "veto_blocked": veto_blocked,
            "gate_attribution": chief_decision.get("gate_attribution"),
        }

    def _synthesize_demo_session(
        self,
        symbols: list[str],
        sym_bundles: dict[str, dict[str, Any]],
        news_bundle: dict[str, Any],
        chart_paths: dict[str, str],
        t0: float,
    ) -> dict[str, Any]:
        """Deterministic high-fidelity dry-run output so users can preview K-line charts, 5 agents & paper fills before adding an API key."""
        tech_reports: dict[str, Any] = {}
        deriv_reports: dict[str, Any] = {}
        best_sym = symbols[0]
        best_score = -1.0
        best_side = "OPEN_LONG"

        for sym in symbols:
            b = sym_bundles[sym]
            t1 = b["tf_1h"]
            t4 = b["tf_4h"]
            d = b["derivatives"]
            bullish = t1["price"] >= t1["ema20"] and t1["rsi14"] < 68
            bias = "BULLISH" if bullish else "BEARISH"
            score = 76 if bullish else 68
            if t1["dist_to_support_pct"] <= 1.8 and bullish:
                score += 10
            if score > best_score:
                best_score = score
                best_sym = sym
                best_side = "OPEN_LONG" if bullish else "OPEN_SHORT"

            tech_reports[sym] = {
                "symbol": sym,
                "bias": bias,
                "chart_pattern": f"[演示视觉解析] 4H 呈现 {t4['ema_alignment']}，1H 在支撑 {t1['nearest_support']} 与阻力 {t1['nearest_resistance']} 间运行，当前量比 {t1['vol_ratio']}x。",
                "structure_4h": f"4H EMA20={t4['ema20']}, ADX={t4['adx14']}, RSI={t4['rsi14']}",
                "structure_1h": f"1H 现价 {t1['price']}，距支撑 {t1['dist_to_support_pct']}%，距阻力 {t1['dist_to_resistance_pct']}%",
                "key_support": t1["nearest_support"],
                "key_resistance": t1["nearest_resistance"],
                "ideal_entry_zone": f"{t1['nearest_support']} ~ {t1['price']}" if bullish else f"{t1['price']} ~ {t1['nearest_resistance']}",
                "invalidation_price": t1["nearest_support"] if bullish else t1["nearest_resistance"],
                "tech_score": score,
                "summary": f"{sym} 技术结构清晰，{'多头占优，适合依托支撑位做波段' if bullish else '上方压制明显，留意阻力位承压回落'}。",
            }
            fr_pct = d.get("funding_rate_pct") or 0.01
            deriv_reports[sym] = {
                "symbol": sym,
                "flow_bias": bias,
                "crowding_risk": "HIGH" if abs(fr_pct) > 0.04 else "LOW",
                "oi_interpretation": f"资金费率 {fr_pct:+.4f}%，4H OI变化 {d.get('oi_change_4h_pct') or 0.0:+.2f}%，大户多空比 {d.get('top_long_short_ratio') or 1.05}。",
                "tokenomics_note": f"市值排名 #{b['radar'].get('rank', '-')}，流通率 {round((b['radar'].get('circulating_ratio') or 1.0) * 100, 1)}%，流动性充足。",
                "squeeze_potential": "SHORT_SQUEEZE" if fr_pct < 0 else "NONE",
                "flow_score": 74 if abs(fr_pct) <= 0.04 else 52,
                "summary": f"合约费率健康未见极端拥挤，盘面流动性良好，支持波段执行。",
            }

        news_report = {
            "macro_regime": "RISK_ON",
            "sentiment_score": 3,
            "coin_catalysts": {s: "无重大利空，跟随主流板块轮动" for s in symbols},
            "event_risk_warning": "宏观日历暂未处于高危数据静默期" if not news_bundle.get("macro_blackout", {}).get("active") else "注意即将公布美国宏观数据",
            "summary": f"[演示新闻研判] 已扫描 {news_bundle.get('total_headlines', 0)} 条加密资讯，整体情绪平稳偏暖，未见突发黑天鹅。",
        }

        challenger_report = {
            "overall_risk_level": "MEDIUM",
            "top_threats": [
                "若 BTC 突然插针跌破 1H 均线，所有前 30 山寨币会同步承压",
                "高进取风控下若止损设得过近，容易被正常波动扫损",
                "建议等待明确结构并严格执行 TP1 后自动移保本损",
            ],
            "per_symbol_objections": {
                best_sym: f"注意 {best_sym} 波动率 ATR 为 {sym_bundles[best_sym]['tf_1h']['atr_pct']}%，止损必须留足至少 1.2 倍 ATR 缓冲。"
            },
            "recommended_caution": "严格遵循以损定仓与 1.5 以上盈亏比，绝不追高。",
        }

        chosen = sym_bundles[best_sym]["tf_1h"]
        price = float(chosen["price"])
        atr = max(float(chosen["atr14"]), price * 0.008)
        if best_side == "OPEN_LONG":
            entry = price
            sl = _smart_round(price - 1.5 * atr)
            tp1 = _smart_round(price + 2.2 * atr)
            tp2 = _smart_round(price + 4.0 * atr)
            regime = "TRENDING_UP"
            strategy = "TREND_PULLBACK"
        else:
            entry = price
            sl = _smart_round(price + 1.5 * atr)
            tp1 = _smart_round(price - 2.2 * atr)
            tp2 = _smart_round(price - 4.0 * atr)
            regime = "TRENDING_DOWN"
            strategy = "SR_REVERSAL"

        chief_decision = {
            "market_regime": regime,
            "selected_strategy": strategy,
            "action": best_side,
            "symbol": best_sym,
            "order_type": "MARKET",
            "entry_price": entry,
            "stop_loss": sl,
            "take_profit_1": tp1,
            "take_profit_2": tp2,
            "confidence": 79,
            "decision_source": "committee",
            "invalidation_condition": f"1H 收盘有效跌破/突破结构止损位 {sl}",
            "reasoning": f"[演示演练模式 - 填入 Gemini API Key 后将由真实 Gemini 看图决策] 综合 5 智能体会诊，{best_sym} 在候选池中结构最清晰，结合 4H/1H K 线图与支撑阻力测算，采用 {strategy} 策略入场 {entry}，止损 {sl}（保留 1.5x ATR 抗插针缓冲），第一止盈 {tp1} 兑现半仓并自动移保本损，第二止盈 {tp2} 博弈波段延展。",
        }

        latency_ms = int((time.perf_counter() - t0) * 1000)
        live_hub.set_node(
            "technical_vision",
            "done",
            "演示视觉与 K 线结构解析完成",
            detail=f"优选 {best_sym.replace('USDT','')} ({tech_reports[best_sym]['bias']} · {tech_reports[best_sym]['tech_score']}分)",
            model="demo/kline-vision",
            duration_ms=max(120, latency_ms // 5),
        )
        live_hub.set_node(
            "derivatives_flow",
            "done",
            "演示合约资金与流通面研判完成",
            detail=f"费率与 OI 健康 · {best_sym.replace('USDT','')} 资金分 {deriv_reports[best_sym]['flow_score']}",
            model="demo/flow-simulator",
            duration_ms=max(80, latency_ms // 6),
        )
        live_hub.set_node(
            "news_macro",
            "done",
            "外部新闻与宏观情绪研判完成",
            detail=f"宏观 {news_report['macro_regime']} · 扫描 {news_bundle.get('total_headlines', 0)} 条快讯",
            model="demo/news-simulator",
            duration_ms=max(80, latency_ms // 6),
        )
        live_hub.set_node(
            "risk_challenger",
            "done",
            "反方挑刺与风险审视完成",
            detail=f"风险评级: {challenger_report['overall_risk_level']} · {challenger_report['recommended_caution']}",
            model="demo/challenger-simulator",
            duration_ms=max(90, latency_ms // 6),
        )
        live_hub.set_node(
            "chief_trader",
            "done",
            f"演示决议: {chief_decision['action']} {best_sym}",
            detail=f"行情 {regime} · 策略 {strategy} · 信心 {chief_decision['confidence']}/100",
            model="demo/chief-simulator",
            duration_ms=max(110, latency_ms // 5),
            log_level="INFO",
        )

        return {
            "candidate_symbols": symbols,
            "chart_paths": chart_paths,
            "technical_reports": tech_reports,
            "derivatives_reports": deriv_reports,
            "news_report": news_report,
            "challenger_report": challenger_report,
            "chief_decision": chief_decision,
            "sym_bundles": sym_bundles,
            "macro_blackout": news_bundle.get("macro_blackout", {"active": False}),
            "models_used": {
                "technical_vision": "demo/kline-vision-simulator",
                "derivatives_flow": "demo/flow-simulator",
                "news_macro": "demo/news-simulator",
                "risk_challenger": "demo/challenger-simulator",
                "chief_trader": "demo/chief-simulator",
            },
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": latency_ms,
        }
